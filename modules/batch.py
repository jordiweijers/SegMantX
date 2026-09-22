#!/usr/bin/env python3
import argparse
import contextlib
import io
import os
import shutil
import time
import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from typing import List, Optional, Tuple, Dict, Any
from modules.chain_self_alignments import chain_self_sequence_alignment
from modules.chain_alignments import chain_sequence_alignment
import multiprocessing
from modules.utils import run_command

######################
## 1. Input parsing ##
######################

MAX_BATCH_SEQUENCES = 1000000

def parse_sequence_list(tsv_path: str) -> List[Tuple[str, str]]:
    '''
    Reads a two-column TSV (fasta_path, linear|circular).
    Args:
        tsv_path (str): Path to the TSV file.
    Returns:
        sequence_list (List[Tuple[str, str]]): A list of tuples where each tuple contains the path to a FASTA file and its topology ('linear' or 'circular').
    Raises:
        ValueError: If the TSV file is not properly formatted (e.g., missing columns, invalid topology values).
    '''
    sequence_list = []
    with open(tsv_path) as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split('\t')
            if len(parts) != 2:
                raise ValueError(f"{tsv_path} line {line_num}: expected 2 tab-separated columns, got {len(parts)}.")
            fasta_path, topology = parts[0].strip(), parts[1].strip().lower()
            if topology not in ('linear', 'circular'):
                raise ValueError(f"{tsv_path} line {line_num}: topology must be 'linear' or 'circular', got '{topology}'.")
            sequence_list.append((fasta_path, topology))
    return sequence_list


def build_sequence_metadata(sequence_list: List[Tuple[str, str]]) -> Dict[str, Dict]:
    '''
    For each (fasta_path, topology) tuple, opens the FASTA with BioPython to extract the sequence ID and sequence length.
    Args:
        sequence_list (List[Tuple[str, str]]): A list of tuples where each tuple contains the path to a FASTA file and its topology ('linear' or 'circular').
    Returns:
        metadata (Dict[str, Dict]): A dictionary keyed by sequence ID, with values containing the path, topology, and sequence length.
    Raises:
        ValueError: If any FASTA file is empty, contains multiple sequences, or if duplicate sequence IDs are found across files.
    '''
    metadata = {}
    for fasta_path, topology in sequence_list:
        parser = SeqIO.parse(fasta_path, "fasta")
        record = next(parser, None)
        if record is None:
            raise ValueError(f"No sequences found in FASTA file: {fasta_path}")
        if next(parser, None) is not None:
            raise ValueError(f"Multiple sequences found in FASTA file: {fasta_path} (expected exactly one)")
        seq_id = record.id
        if seq_id in metadata:
            raise ValueError(f"Duplicate sequence ID '{seq_id}' found (files: {metadata[seq_id]['path']} and {fasta_path}).")
        metadata[seq_id] = {'path': fasta_path, 'topology': topology, 'seq_len': len(record.seq)}
    return metadata


##########################
## 2. FASTA preparation ##
##########################

def prepare_combined_fasta(sequence_metadata: Dict[str, Dict], output_fasta_path: str) -> str:
    '''
    Writes a single multi-FASTA file from all sequences in sequence_metadata. Circular sequences are doubled (sequence concatenated with itself) so that wrap-around BLAST hits are detectable — same trick as in generate_alignments.py. Sequence IDs are preserved so BLAST output can be grouped by ID later.
    Args:
        sequence_metadata (Dict[str, Dict]): A dictionary keyed by sequence ID, with values containing the path, topology, and sequence length.
        output_fasta_path (str): The path where the combined FASTA file will be written.
    Returns:
        output_fasta_path (str): The path where the combined FASTA file was written.
    Raises:
        ValueError: If any sequence ID in sequence_metadata does not match the ID in its corresponding FASTA file, or if any FASTA file cannot be read.
    '''
    with open(output_fasta_path, "w") as out_handle:
        for seq_id, meta in sequence_metadata.items():
            record = next(SeqIO.parse(meta['path'], "fasta"))
            if record.id != seq_id:
                raise ValueError(f"Sequence ID mismatch in {meta['path']}: expected '{seq_id}', got '{record.id}'.")
            if meta['topology'] == 'circular':
                record = SeqRecord(
                    Seq(str(record.seq) * 2),
                    id=record.id,
                    description=record.description
                )
            SeqIO.write(record, out_handle, "fasta")
    return output_fasta_path


##############
## 3. BLAST ##
##############

def build_makeblastndb_command(subject_fasta: str, db_dir: str) -> Tuple[List[str], str]:
    '''
    Builds the makeblastdb command for the combined subject FASTA. Creates db_dir if it does not exist.
    Args:
        subject_fasta (str): Path to the combined subject FASTA file.
        db_dir (str): Directory where the BLAST database files will be created.
    Returns:
        cmd (list[str]): The makeblastdb command as a list of arguments.
        db_prefix (str): The database prefix path to pass to blastn.
    '''
    os.makedirs(db_dir, exist_ok=True)
    db_prefix = os.path.join(db_dir, os.path.splitext(os.path.basename(subject_fasta))[0])
    cmd = [
        "makeblastdb",
        "-in", subject_fasta,
        "-dbtype", "nucl",
        "-out", db_prefix
    ]
    return cmd, db_prefix


def build_blastn_command(query_fasta: str, db_prefix: str, output_file: str, params: Dict[str, Any]) -> List[str]:
    '''
    Builds the blastn command for the combined query FASTA against the subject database.
    params keys: evalue, word_size, min_identity_percentage, num_threads, max_target_seqs.
    Always uses outfmt 7 so qseqid and sseqid are present in every output row.
    Also sets -dust no and -soft_masking F (consistent with existing generate_alignments.py).
    max_target_seqs must exceed the number of sequences in the subject database, otherwise
    BLAST silently truncates hits to its default of 500 target sequences per query.
    Args:
        query_fasta (str): Path to the combined query FASTA file.
        db_prefix (str): The database prefix path to pass to blastn.
    Returns:
        cmd (list[str]): The blastn command as a list of arguments.
    '''
    cmd = [
        "blastn",
        "-query", query_fasta,
        "-db", db_prefix,
        "-out", output_file,
        "-outfmt", "7",
        "-evalue", str(params["evalue"]),
        "-word_size", str(params["word_size"]),
        "-perc_identity", str(params["min_identity_percentage"]),
        "-num_threads", str(params["num_threads"]),
        "-max_target_seqs", str(params["max_target_seqs"]),
        "-dust", "no",
        "-soft_masking", "F"
    ]
    return cmd


def run_blast(query_fasta: str, subject_fasta: str, output_dir: str, params: Dict[str, Any]) -> str:
    '''
    Orchestrates the two BLAST steps:
      1. build_makeblastdb_command → run_command (logged to output_dir/makeblastdb.log)
      2. build_blastn_command → run_command (logged to output_dir/blastn.log)
    Args:
        query_fasta (str): Path to the combined query FASTA file.
        subject_fasta (str): Path to the combined subject FASTA file.
        output_dir (str): Directory to store intermediate and log files.
        params (Dict[str, Any]): BLAST parameters.
    Returns: 
        blast_output_path (str): Path to the BLAST output file.
    '''
    db_dir = os.path.join(output_dir, "blastdb")
    makeblastdb_cmd, db_prefix = build_makeblastndb_command(subject_fasta, db_dir)
    run_command(makeblastdb_cmd, os.path.join(output_dir, "makeblastdb.log"))
    blast_output_path = os.path.join(output_dir, "blast_output.tsv")
    blastn_cmd = build_blastn_command(query_fasta, db_prefix, blast_output_path, params)
    run_command(blastn_cmd, os.path.join(output_dir, "blastn.log"))
    return blast_output_path


###################################
## 4. Parse & group BLAST output ##
###################################

def parse_and_group_blast_output(blast_output_path: str) -> Dict[Tuple[str, str], pd.DataFrame]:
    '''
    Reads the BLAST format 7 output, retaining columns:
        qseqid, sseqid, qstart, qend, sstart, send, pident
    Filters out true diagonal self-hits (qseqid == sseqid and qstart == sstart and qend == send).
    Groups hits by (qseqid, sseqid) and returns a dict:
        {(qseqid, sseqid): DataFrame with columns [qstart, qend, sstart, send, pident]}
    Pairs with no hits after filtering are omitted from the dict.
    Args:
        blast_output_path (str): Path to the BLAST output file in format 7.
    Returns:
        pair_hits (Dict[Tuple[str, str], pd.DataFrame]): A dictionary keyed by (qseqid, sseqid) tuples, with values being DataFrames containing the columns [qstart, qend, sstart, send, pident] for each hit between that query and subject.
    Raises:
        ValueError: If the BLAST output file is empty, if it does not contain the expected columns, or if the format is not as expected.
    '''
    try:
        df = pd.read_csv(blast_output_path, sep='\t', comment='#', header=None)[[0, 1, 6, 7, 8, 9, 2, 3, 4, 5, 10, 11]]
    except pd.errors.EmptyDataError:
        raise ValueError(f"No BLAST hits found in {blast_output_path}.")
    except KeyError:
        raise ValueError(f"Unexpected BLAST output format in {blast_output_path}: expected at least 12 columns in format 7.")
    df.columns = ['qseqid', 'sseqid', 'qstart', 'qend', 'sstart', 'send', 'pident', 'length', 'mismatch', 'gapopen', 'evalue', 'bitscore']
    pair_hits = {}
    for (qseqid, sseqid), group in df.groupby(['qseqid', 'sseqid'], sort=False):
        pair_hits[(qseqid, sseqid)] = group[['qstart', 'qend', 'sstart', 'send', 'pident', 'length', 'mismatch', 'gapopen', 'evalue', 'bitscore']].reset_index(drop=True)
    return pair_hits


#######################
## 5. Chain one pair ##
#######################

def chain_pair(
        qseqid: str,
        sseqid: str,
        hits_df: pd.DataFrame,
        q_meta: Dict[str, Any],
        s_meta: Dict[str, Any],
        params: Dict[str, Any]
        ) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    '''
    Routes a single (qseqid, sseqid) pair to the correct chaining function:
      - qseqid == sseqid  →  chain_self_sequence_alignment()
      - qseqid != sseqid  →  chain_sequence_alignment()
    Passes hits_df directly as the input_file argument (DataFrame input already
    supported by both chaining functions).
    q_meta and s_meta are the pre-looked-up metadata dicts for the query and subject.
    Prepends query_id and subject_id columns to the returned DataFrame.
    Args:
        qseqid (str): Query sequence ID.
        sseqid (str): Subject sequence ID.
        hits_df (pd.DataFrame): DataFrame containing the BLAST hits for this pair, with columns [qstart, qend, sstart, send, pident, length, mismatch, gapopen, evalue, bitscore].
        q_meta (Dict[str, Any]): Metadata dictionary for the query sequence, containing keys 'path', 'topology', and 'seq_len'.
        s_meta (Dict[str, Any]): Metadata dictionary for the subject sequence, containing keys 'path', 'topology', and 'seq_len'.
        params (Dict[str, Any]): Chaining parameters, containing keys 'max_gap', 'scaled_gap', and 'min_length'.
    Returns:
        Tuple of (chained_result, index_map):
          chained_result: DataFrame with columns [query_id, subject_id, ID, ...], or None if no valid chains.
          index_map: Enriched DataFrame with all BLAST columns and normalized coordinates, or None.
    '''
    chaining_input = hits_df[['qstart', 'qend', 'sstart', 'send', 'pident']]
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        if qseqid == sseqid:
            out = chain_self_sequence_alignment(
                input_file=chaining_input,
                max_gap=params['max_gap'],
                scaled_gap=params['scaled_gap'],
                seq_len=q_meta['seq_len'] if q_meta['topology'] == 'circular' else None,
                is_query_circular=(q_meta['topology'] == 'circular'),
                min_len=params['min_length'],
                output_file='',
                return_index_map=True
            )
        else:
            out = chain_sequence_alignment(
                input_file=chaining_input,
                max_gap=params['max_gap'],
                scaled_gap=params['scaled_gap'],
                seq_len_query=q_meta['seq_len'] if q_meta['topology'] == 'circular' else None,
                seq_len_subject=s_meta['seq_len'] if s_meta['topology'] == 'circular' else None,
                is_query_circular=(q_meta['topology'] == 'circular'),
                is_subject_circular=(s_meta['topology'] == 'circular'),
                min_len=params['min_length'],
                output_file='',
                return_index_map=True
            )
    result, index_map = out if isinstance(out, tuple) else (out, None)
    if not isinstance(result, pd.DataFrame) or result.empty or 'ID' not in result.columns:
        return None, None
    degenerate = (
        ((result['s.start'] == result['s.end']) & (result['chain_topology_subject'] == 'circular')) |
        ((result['q.start'] == result['q.end']) & (result['chain_topology_query'] == 'circular'))
    )
    result = pd.DataFrame(result.loc[~degenerate]).reset_index(drop=True)
    if result.empty:
        return None, None
    result.insert(0, 'query_id', qseqid)
    result.insert(1, 'subject_id', sseqid)
    if index_map is not None:
        index_map = normalize_index_map(index_map, hits_df, q_meta, s_meta, is_self=(qseqid == sseqid))
    return result, index_map

def _chain_pair_unpack(args: tuple) -> Tuple[str, str, Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    qseqid, sseqid = args[0], args[1]
    result, index_map = chain_pair(*args)
    return qseqid, sseqid, result, index_map


##############################
## 5b. Normalize index map  ##
##############################

def normalize_index_map(
        index_map: pd.DataFrame,
        hits_df: pd.DataFrame,
        q_meta: Dict[str, Any],
        s_meta: Dict[str, Any],
        is_self: bool
        ) -> pd.DataFrame:
    '''
    Enriches index_map with all BLAST columns by joining back to hits_df on coordinates,
    then normalizes any coordinates exceeding seq_len back to real (non-doubled) space.
    For self-alignments, remove_duplicate_hits may have swapped query/subject coordinates
    for some rows, so both orientations are tried when the forward join leaves unmatched rows.
    Args:
        index_map (pd.DataFrame): DataFrame with columns [alignment_hit_index, q.start, q.end, s.start, s.end, q.strand, s.strand].
        hits_df (pd.DataFrame): Full BLAST hits DataFrame with columns [qstart, qend, sstart, send, pident, length, mismatch, gapopen, evalue, bitscore].
        q_meta (Dict[str, Any]): Query metadata with keys 'topology' and 'seq_len'.
        s_meta (Dict[str, Any]): Subject metadata with keys 'topology' and 'seq_len'.
        is_self (bool): True if this is a self-alignment (qseqid == sseqid).
    Returns:
        enriched (pd.DataFrame): index_map with all BLAST columns added and coordinates normalized to real space.
    '''
    blast_cols = ['pident', 'length', 'mismatch', 'gapopen', 'evalue', 'bitscore']
    join_cols = ['q.start', 'q.end', 's.start', 's.end']
    index_map = index_map.reset_index(drop=True)
    hits_fwd = hits_df.rename(columns={'qstart': 'q.start', 'qend': 'q.end', 'sstart': 's.start', 'send': 's.end'}).drop_duplicates(subset=join_cols, keep='first')
    merged = index_map.merge(hits_fwd[join_cols + blast_cols], on=join_cols, how='left')
    if is_self:
        unmatched = merged['pident'].isna()
        if unmatched.any():
            hits_swp = hits_df.rename(columns={'sstart': 'q.start', 'send': 'q.end', 'qstart': 's.start', 'qend': 's.end'}).drop_duplicates(subset=join_cols, keep='first')
            filled = index_map[unmatched].merge(hits_swp[join_cols + blast_cols], on=join_cols, how='left')
            merged.loc[unmatched, blast_cols] = filled[blast_cols].values
    q_seq_len = q_meta['seq_len'] if q_meta['topology'] == 'circular' else None
    s_seq_len = s_meta['seq_len'] if s_meta['topology'] == 'circular' else None
    for col in ['q.start', 'q.end']:
        if q_seq_len:
            merged.loc[merged[col] > q_seq_len, col] -= q_seq_len
    for col in ['s.start', 's.end']:
        if s_seq_len:
            merged.loc[merged[col] > s_seq_len, col] -= s_seq_len
    col_order = ['alignment_hit_index', 'pident', 'length', 'mismatch', 'gapopen', 'q.start', 'q.end', 's.start', 's.end', 'evalue', 'bitscore', 'q.strand', 's.strand']
    return merged[col_order]


################################
## 6. Parallel chaining       ##
################################

def run_chaining_parallel(
        pair_hits: Dict[Tuple[str, str], pd.DataFrame],
        query_metadata: Dict[str, Dict],
        subject_metadata: Dict[str, Dict],
        params: Dict[str, Any],
        threads: int,
        output_dir: str,
        chunksize: int = None
        ) -> None:
    '''
    Chains all (qseqid, sseqid) pairs in pair_hits in parallel, writing results to
    chaining_output.tsv incrementally as each pair completes. Writes each completed pair
    to chaining_checkpoint.tsv so an interrupted run can be resumed via
    filter_remaining_pairs. Deletes the checkpoint on successful completion.
    Whether to append to an existing chaining_output.tsv or overwrite it is determined
    by the presence of chaining_checkpoint.tsv: present means resuming, absent means fresh.
    Args:
        pair_hits (Dict[Tuple[str, str], pd.DataFrame]): Pairs to chain — already filtered to exclude done pairs.
        query_metadata (Dict[str, Dict]): A dictionary keyed by query sequence ID, with values containing the path, topology, and sequence length.
        subject_metadata (Dict[str, Dict]): A dictionary keyed by subject sequence ID, with values containing the path, topology, and sequence length.
        params (Dict[str, Any]): Chaining parameters, containing keys 'max_gap', 'scaled_gap', and 'min_length'.
        threads (int): Number of threads to use for parallel chaining.
        output_dir (str): Directory where chaining_output.tsv and chaining_checkpoint.tsv are written.
        chunksize (int): Number of pairs per worker task for imap_unordered. If None, defaults to min(len(pair_hits) // (threads * 4), 1000), giving each worker ~4 rounds of work capped at 1000 pairs per chunk (Default: None).
    Returns:
        None
    '''
    checkpoint_path = os.path.join(output_dir, "chaining_checkpoint.tsv")
    output_path = os.path.join(output_dir, "chaining_output.tsv")
    indices_path = os.path.join(output_dir, "chaining_output.tsv.indices")
    args_list = [
        (qseqid, sseqid, hits_df, query_metadata[qseqid], subject_metadata[sseqid], params)
        for (qseqid, sseqid), hits_df in pair_hits.items()
    ]
    if chunksize is None:
        chunksize = max(1, min(len(args_list) // (threads * 4), 1000))
    resuming = os.path.isfile(checkpoint_path)
    file_mode = 'a' if resuming else 'w'
    output_has_content = os.path.isfile(output_path) and os.path.getsize(output_path) > 0
    indices_has_content = os.path.isfile(indices_path) and os.path.getsize(indices_path) > 0
    with multiprocessing.Pool(threads) as pool:
        with open(checkpoint_path, 'a') as ckpt_f, open(output_path, file_mode) as out_f, open(indices_path, file_mode) as idx_f:
            write_header = not output_has_content
            write_indices_header = not indices_has_content
            for qseqid, sseqid, result, index_map in pool.imap_unordered(_chain_pair_unpack, args_list, chunksize=chunksize):
                if result is not None:
                    result.to_csv(out_f, sep='\t', index=False, header=write_header)
                    out_f.flush()
                    write_header = False
                if index_map is not None:
                    index_map.insert(0, 'query_id', qseqid)
                    index_map.insert(1, 'subject_id', sseqid)
                    index_map.to_csv(idx_f, sep='\t', index=False, header=write_indices_header)
                    idx_f.flush()
                    write_indices_header = False
                ckpt_f.write(f"{qseqid}\t{sseqid}\n")
                ckpt_f.flush()
    os.remove(checkpoint_path)


###########################
## 7. Output validation  ##
###########################

def _validate_fasta(fasta_path: str, expected_ids: set) -> None:
    '''
    Validates an existing FASTA file.
    Args:
        fasta_path (str): The path to the FASTA file to validate.
        expected_ids (set): A set of sequence IDs that are expected to be present in the FASTA file.
    Returns:
        None
    Raises:
        FileNotFoundError: If the FASTA file does not exist.
        ValueError: If the FASTA file is empty, contains no FASTA headers, contains non-IUPAC characters in sequence lines, or is missing any expected sequence IDs.
    '''
    # Check if the file exists and is not empty.
    if not os.path.isfile(fasta_path):
        raise FileNotFoundError("File not found")
    if os.path.getsize(fasta_path) == 0:
        raise ValueError("File is empty")
    
    # Check for FASTA headers and collect found IDs, while also validating that sequence lines contain only ATCG characters.
    found_ids = set()
    with open(fasta_path) as f:
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                found_ids.add(line[1:].split()[0])
            elif line and found_ids:
                if not all(c in 'ATCGRYSWKMBDHVNUatcgryswkmbdhvnu' for c in line):
                    raise ValueError(f"Non-ATCG characters found in sequence lines of '{next(iter(found_ids))}'.")
    if not found_ids:
        raise ValueError("No FASTA headers found")
    missing = expected_ids - found_ids
    if missing:
        raise ValueError(f"{len(missing)} expected ID(s) not found (e.g. '{next(iter(missing))}')")
    
BLAST_EXPECTED_FIELDS = {
    0: 'query acc.ver',
    1: 'subject acc.ver',
    2: '% identity',
    6: 'q. start',
    7: 'q. end',
    8: 's. start',
    9: 's. end',
} 

def _validate_blast_output(blast_path: str, query_ids: set, subject_ids: set) -> None:
    '''
    Validate an existing BLAST output file.
    Args:
        blast_path (str): The path to the BLAST output file in format 7.
        query_ids (set): A set of valid query sequence IDs that should be present in the qseqid column of the BLAST output.
        subject_ids (set): A set of valid subject sequence IDs that should be present in the sseqid column of the BLAST output.
    Returns:
        None
    Raises:
        FileNotFoundError: If the BLAST output file does not exist.
        ValueError: If the BLAST output file is empty or contains incorrect BLAST output format, or contains query/subject IDs not in the expected ID sets.
    '''
    # Check if the file exists and is not empty.
    if not os.path.isfile(blast_path):
        raise FileNotFoundError("File not found")
    if os.path.getsize(blast_path) == 0:
        raise ValueError("File is empty")
    
    # Check for the presence of the format 7 header and validate expected fields.
    with open(blast_path) as f:
        for line in f:
            if line.startswith('# Fields:'):
                fields = [field.strip() for field in line[len('# Fields:'):].split(',')]
                for pos, expected in BLAST_EXPECTED_FIELDS.items():
                    if len(fields) <= pos or fields[pos] != expected:
                        raise ValueError(f"Expected '{expected}' at field position {pos}, got '{fields[pos] if len(fields) > pos else 'missing'}'")
                break
        else:
            raise ValueError("missing BLAST format 7 header ('# Fields: ...')")
    
    # Check for unknown query and subject IDs in the BLAST output.
    try:
        df = pd.read_csv(blast_path, sep='\t', comment='#', header=None, usecols=[0, 1])
        unknown_qids = set(df.iloc[:, 0].astype(str)) - query_ids
        unknown_sids = set(df.iloc[:, 1].astype(str)) - subject_ids
        if unknown_qids:
            raise ValueError(f"query ID(s) not in sequence list (e.g. '{next(iter(unknown_qids))}')")
        if unknown_sids:
            raise ValueError(f"subject ID(s) not in sequence list (e.g. '{next(iter(unknown_sids))}')")
    except pd.errors.EmptyDataError:
        pass  # BLAST ran but found no hits — valid

_CHAINING_REQUIRED_COLS = ['query_id', 'subject_id', 'ID', 'alignment_hits_indices', 'q.start', 'q.end', 's.start', 's.end', 'mean_percent_identity[%]', 'q.strand', 's.strand', 'n_alignment_hits', 'alignment_hit_to_chain_contribution[%]', 'chain_topology_query', 'chain_topology_subject', 'q_length', 's_length']

def _validate_chaining_output(chaining_path: str, query_ids: set, subject_ids: set) -> None:
    '''
    Validate an existing chaining output file.
    Args:
        chaining_path (str): The path to the chaining output file (chaining_output.tsv).
        query_ids (set): A set of valid query sequence IDs that should be present in the query_id column of the chaining output.
        subject_ids (set): A set of valid subject sequence IDs that should be present in the subject_id column of the chaining output.
    Returns:
        None
    Raises:
        FileNotFoundError: If the chaining output file does not exist.
    '''
    # Check if the file exists.
    if not os.path.isfile(chaining_path):
        raise FileNotFoundError("file not found")
    # An empty file is valid: chaining ran but no pairs produced chains.
    if os.path.getsize(chaining_path) == 0:
        return
    
    # Check for unknown query and subject IDs and check for correct columns in the chaining output. 
    try:
        df = pd.read_csv(chaining_path, sep='\t', usecols=lambda c: c in _CHAINING_REQUIRED_COLS)
        missing_cols = set(_CHAINING_REQUIRED_COLS) - set(df.columns)
        if missing_cols:
            raise ValueError(f"missing column(s) in chaining output: {sorted(missing_cols)}")
        unknown_qids = set(df['query_id'].astype(str)) - query_ids
        unknown_sids = set(df['subject_id'].astype(str)) - subject_ids
        if unknown_qids:
            raise ValueError(f"query ID(s) not in sequence list (e.g. '{next(iter(unknown_qids))}')")
        if unknown_sids:
            raise ValueError(f"subject ID(s) not in sequence list (e.g. '{next(iter(unknown_sids))}')")
    except pd.errors.EmptyDataError:
        pass  # Chaining ran but found no hits — valid

def check_existing_outputs(
        output_dir: str,
        query_metadata: Dict[str, Dict],
        subject_metadata: Dict[str, Dict]
        ) -> Dict[str, bool]:
    '''
    Validates existing intermediate and final output files in output_dir against the
    provided sequence metadata. Prints a one-line status per artifact.
    Returns:
        Dict with keys 'combined_fasta', 'blast', 'chaining' → True if valid/skippable.
    '''
    if not os.path.isdir(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        return {'combined_fasta': False, 'blast': False, 'chaining': False}
    else:
        print("Checking existing output files ...")
        query_ids = set(query_metadata.keys())
        subject_ids = set(subject_metadata.keys())

        # Validate combined FASTA files.
        try:
            _validate_fasta(os.path.join(output_dir, "combined_queries.fasta"), query_ids)
            _validate_fasta(os.path.join(output_dir, "combined_subjects.fasta"), subject_ids)
            combined_fasta_ok = True
            print("  [OK] Combined FASTA files — will skip FASTA preparation.")
        except Exception as e:
            combined_fasta_ok = False
            print(f"  [--] Combined FASTA files: {e}.")

        # Validate BLAST output file.
        try:
            _validate_blast_output(os.path.join(output_dir, "blast_output.tsv"), query_ids, subject_ids)
            blast_ok = True
            print("  [OK] blast_output.tsv — will skip BLAST.")
        except Exception as e:
            blast_ok = False
            print(f"  [--] blast_output.tsv: {e}.")

        # Validate chaining output file.
        if os.path.isfile(os.path.join(output_dir, "chaining_checkpoint.tsv")):
            chaining_ok = False
            print("  [--] chaining_output.tsv: interrupted run detected, will resume.")
        else:
            try:
                _validate_chaining_output(os.path.join(output_dir, "chaining_output.tsv"), query_ids, subject_ids)
                chaining_ok = True
                print("  [OK] chaining_output.tsv — already complete.")
            except Exception as e:
                chaining_ok = False
                print(f"  [--] chaining_output.tsv: {e}.")

    return {
        'combined_fasta': combined_fasta_ok,
        'blast': blast_ok,
        'chaining': chaining_ok,
   }

def filter_remaining_pairs(
        pair_hits: Dict[Tuple[str, str], pd.DataFrame],
        checkpoint_path: str
        ) -> Dict[Tuple[str, str], pd.DataFrame]:
    '''
    Reads chaining_checkpoint.tsv and returns a filtered copy of pair_hits containing
    only pairs that have not yet been processed. Prints a resume summary.
    Args:
        pair_hits (Dict[Tuple[str, str], pd.DataFrame]): Full set of pairs from BLAST output.
        checkpoint_path (str): Path to chaining_checkpoint.tsv.
    Returns:
        remaining (Dict[Tuple[str, str], pd.DataFrame]): Filtered pair_hits excluding already-completed pairs.
    '''
    done_pairs = set()
    with open(checkpoint_path) as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) == 2:
                done_pairs.add((parts[0], parts[1]))
    remaining = {k: v for k, v in pair_hits.items() if k not in done_pairs}
    print(f"  Resuming: {len(done_pairs)} pair(s) already done, {len(remaining)} remaining.")
    return remaining


##############################
## 8. Main orchestration    ##
##############################

def run_batch(
        query_list_path: str,
        subject_list_path: str,
        output_dir: str,
        threads: int,
        blast_params: Dict[str, Any],
        chaining_params: Dict[str, Any],
        force: bool = False,
        keep_intermediates: bool = False,
        dev_allow_large_batch: bool = False
        ) -> None:
    '''
    Top-level function that wires all steps together:
      1. parse_sequence_list + build_sequence_metadata for queries and subjects
      2. prepare_combined_fasta → combined_queries.fasta, combined_subjects.fasta
      3. run_blast → blast_output.tsv
      4. parse_and_group_blast_output → pair_hits dict
      5. run_chaining_parallel → chaining_output.tsv (written incrementally)
    Unless keep_intermediates is True, removes combined_queries.fasta,
    combined_subjects.fasta, blast_output.tsv, and blastdb/ on successful completion.
    Args:
        dev_allow_large_batch (bool): If True, bypasses the MAX_BATCH_SEQUENCES cap (Default: False).
    Raises:
        ValueError: If the query or subject list contains more than MAX_BATCH_SEQUENCES sequences
            and dev_allow_large_batch is False.
    '''
    query_metadata = build_sequence_metadata(parse_sequence_list(query_list_path))
    subject_metadata = build_sequence_metadata(parse_sequence_list(subject_list_path))

    if not dev_allow_large_batch:
        if len(query_metadata) > MAX_BATCH_SEQUENCES:
            raise ValueError(f"Batch mode supports at most {MAX_BATCH_SEQUENCES} query sequences, got {len(query_metadata)}.")
        if len(subject_metadata) > MAX_BATCH_SEQUENCES:
            raise ValueError(f"Batch mode supports at most {MAX_BATCH_SEQUENCES} subject sequences, got {len(subject_metadata)}.")
    elif len(query_metadata) > MAX_BATCH_SEQUENCES or len(subject_metadata) > MAX_BATCH_SEQUENCES:
        print(f"  WARNING: sequence cap bypassed ({len(query_metadata)} query, {len(subject_metadata)} subject) — this module is not fully tested at this scale.")

    if force:
        os.makedirs(output_dir, exist_ok=True)
        checkpoint_path = os.path.join(output_dir, "chaining_checkpoint.tsv")
        if os.path.isfile(checkpoint_path):
            os.remove(checkpoint_path)
        existing = {'combined_fasta': False, 'blast': False, 'chaining': False}
        print("  Force mode: all steps will be recomputed.")
    else:
        existing = check_existing_outputs(output_dir, query_metadata, subject_metadata)
        if existing['combined_fasta'] and existing['blast'] and existing['chaining']:
            print("\nAll outputs already exist and are valid.")
            print("Use --force to recompute.")
            return

    if not existing['combined_fasta']:
        print(f"Step 1/3: Preparing combined FASTA files ...")
        start = time.time()
        prepare_combined_fasta(query_metadata, os.path.join(output_dir, "combined_queries.fasta"))
        prepare_combined_fasta(subject_metadata, os.path.join(output_dir, "combined_subjects.fasta"))
        print(f"  Done [{round(time.time() - start, 2)}s]")
        existing['blast'] = False
    else:
        print("Step 1/3: Preparing combined FASTA files ... (skipped)")

    if not existing['blast']:
        print(f"Step 2/3: Running BLAST ...")
        start = time.time()
        blast_params["max_target_seqs"] = len(subject_metadata) + 100 # Add a buffer to ensure all hits are captured and not truncated by BLAST's default limit of 500.
        run_blast(os.path.join(output_dir, "combined_queries.fasta"), os.path.join(output_dir, "combined_subjects.fasta"), output_dir, blast_params)
        print(f"  Done [{round(time.time() - start, 2)}s]")
        existing['chaining'] = False
        for stale in ("chaining_checkpoint.tsv", "chaining_output.tsv", "chaining_output.tsv.indices"):
            stale_path = os.path.join(output_dir, stale)
            if os.path.isfile(stale_path):
                os.remove(stale_path)
    else:
        print("Step 2/3: Running BLAST ... (skipped)")

    if not existing['chaining']:
        print(f"Step 3/3: Chaining alignments ...")
        start = time.time()
        pair_hits = parse_and_group_blast_output(os.path.join(output_dir, "blast_output.tsv"))
        checkpoint_path = os.path.join(output_dir, "chaining_checkpoint.tsv")
        if os.path.isfile(checkpoint_path):
            pair_hits = filter_remaining_pairs(pair_hits, checkpoint_path)
        if not pair_hits:
            print("  All pairs already completed in previous run.")
            if os.path.isfile(checkpoint_path):
                os.remove(checkpoint_path)
        else:
            run_chaining_parallel(pair_hits, query_metadata, subject_metadata, chaining_params, threads, output_dir)
        print(f"  Done [{round(time.time() - start, 2)}s]")
    else:
        print("Step 3/3: Chaining alignments ... (skipped)")

    if not keep_intermediates:
        for fname in ("combined_queries.fasta", "combined_subjects.fasta", "blast_output.tsv"):
            fpath = os.path.join(output_dir, fname)
            if os.path.isfile(fpath):
                os.remove(fpath)
        blastdb_dir = os.path.join(output_dir, "blastdb")
        if os.path.isdir(blastdb_dir):
            shutil.rmtree(blastdb_dir)

def main():
    parser = argparse.ArgumentParser(
        description=f"Runs the full SegMantX pipeline for multiple query and subject sequences (all-vs-all). WARNING: batch mode is still under development and not fully tested — use with caution. Maximum number of sequences is limited to {MAX_BATCH_SEQUENCES}"
    )

    parser.add_argument("module", type=str, help="Name of the module being executed.")
    parser.add_argument("--query_list", "--ql", required=True, type=str,
                        help="TSV file with two columns: path to query FASTA, topology (linear|circular).")
    parser.add_argument("--subject_list", "--sl", required=True, type=str,
                        help="TSV file with two columns: path to subject FASTA, topology (linear|circular).")
    parser.add_argument("-o", "--output_dir", required=True, type=str,
                        help="Directory where blast_output.txt and chaining_output.tsv will be written.")
    parser.add_argument("-T", "--threads", type=int, default=1,
                        help="Number of threads — used first for BLAST, then for parallel chaining (Default: 1).")
    parser.add_argument("-e", "--evalue", type=float, default=1e-9,
                        help="E-value threshold for BLASTn (Default: 1e-9).")
    parser.add_argument("-i", "--min_identity_percentage", type=int, default=60,
                        help="Minimum percentage identity for BLASTn matches (Default: 60).")
    parser.add_argument("-W", "--word_size", type=int, default=11,
                        help="Word size for BLASTn (Default: 11).")
    parser.add_argument("-G", "--max_gap", type=int, default=5000,
                        help="Maximum gap size between alignment hits for chaining (Default: 5000).")
    parser.add_argument("-SG", "--scaled_gap", type=float, default=1.0,
                        help="Minimum scaled gap between alignment hits for chaining (Default: 1.0).")
    parser.add_argument("-ml", "--min_length", type=int, default=200,
                        help="Minimum alignment hit length for chaining (Default: 200).")
    parser.add_argument("--force", "-f", action="store_true", default=False,
                        help="Recompute all steps, ignoring any existing output files (Default: False).")
    parser.add_argument("--keep-intermediates", action="store_true", default=False,
                        help="Keep intermediate files (combined FASTAs, blast_output.tsv, blastdb/) after completion (Default: False).")
    parser.add_argument("--dev", action="store_true", default=False,
                        help=argparse.SUPPRESS)

    args = parser.parse_args()

    print("Starting SegMantX batch mode ...")
    print("WARNING: batch mode is still under development and not fully tested — use with caution.")
    print(f"WARNING: batch mode supports at most {MAX_BATCH_SEQUENCES} query and {MAX_BATCH_SEQUENCES} subject sequences per run.")
    print(f"\nModule {args.module} will use the following parameters:")
    print(f"  Query list:                    {args.query_list}")
    print(f"  Subject list:                  {args.subject_list}")
    print(f"  Output directory:              {args.output_dir}")
    print(f"  Threads:                       {args.threads}")
    print(f"  E-value:                       {args.evalue}")
    print(f"  Min identity [%]:              {args.min_identity_percentage}")
    print(f"  Word size:                     {args.word_size}")
    print(f"  Maximum gap [bp]:              {args.max_gap}")
    print(f"  Scaled gap:                    {args.scaled_gap}")
    print(f"  Minimum alignment length [bp]: {args.min_length}")
    print(f"  Force recompute:               {args.force}")
    print(f"  Keep intermediates:            {args.keep_intermediates}")
    print()

    blast_params = {
        "evalue": args.evalue,
        "min_identity_percentage": args.min_identity_percentage,
        "word_size": args.word_size,
        "num_threads": args.threads
    }
    chaining_params = {
        "max_gap": args.max_gap,
        "scaled_gap": args.scaled_gap,
        "min_length": args.min_length
    }

    total_start = time.time()
    run_batch(
        query_list_path=args.query_list,
        subject_list_path=args.subject_list,
        output_dir=args.output_dir,
        threads=args.threads,
        blast_params=blast_params,
        chaining_params=chaining_params,
        force=args.force,
        keep_intermediates=args.keep_intermediates,
        dev_allow_large_batch=args.dev,
    )
    print(f"\nTotal runtime: {round(time.time() - total_start, 2)}s")
    print("SegMantX batch mode finished successfully.")


if __name__ == "__main__":
    main()
