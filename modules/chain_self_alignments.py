#!/usr/bin/env python3
import argparse
import sys
import pandas as pd 
import numpy as np 
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix
from collections import defaultdict
from modules.common_functions import *
import time

##########################################################
## Functions to convert local alignment hit coordinates ##
##########################################################

def remove_duplicate_hits(alignment_coordinate_data):
    """
    Ensure unique hits in the DataFrame by adjusting query and subject coordinates.
    This step is required for the duplication detection on the same sequence
    as query and subject hits are mapped to the same sequence and avoids redundancy.
    """
    condition = (alignment_coordinate_data['q.start'] + alignment_coordinate_data['q.end']) > (alignment_coordinate_data['s.start'] + alignment_coordinate_data['s.end'])
    alignment_coordinate_data.loc[condition, ['q.start', 's.start']] = alignment_coordinate_data.loc[condition, ['s.start', 'q.start']].values
    alignment_coordinate_data.loc[condition, ['q.end', 's.end']] = alignment_coordinate_data.loc[condition, ['s.end', 'q.end']].values
    alignment_coordinate_data = alignment_coordinate_data.drop_duplicates(subset=['q.start', 'q.end', 's.start', 's.end'], keep='first')
    return alignment_coordinate_data

def filter_multimer_hits(alignment_coordinate_data, seq_len):
    '''
    Removes hits that have been artificially created towards duplication detection on the same sequence,
    if the sequence has a circular topology.
    '''
    condition = ~(((alignment_coordinate_data.iloc[:, 0] == 1) & (alignment_coordinate_data.iloc[:, 1] == seq_len)) | 
              ((alignment_coordinate_data.iloc[:, 2] == 1) & (alignment_coordinate_data.iloc[:, 3] == seq_len)))
    return alignment_coordinate_data[condition]

######################################################################
## Functions chaining local alignments into segments (i.e., chains) ##
######################################################################

def duplicate_duplicates(chained_hits):
    '''
    Function duplicates unique chain coordinates as the chains correspond to the same sequence.
    (Intially, duplicate hits have been removed for chaining purposes.)
    '''
    df = chained_hits.copy()
    df['temp_q_start'] = df['q.start']
    df['q.start'] = df['s.start']
    df['s.start'] = df['temp_q_start']

    df['temp_q_end'] = df['q.end']
    df['q.end'] = df['s.end']
    df['s.end'] = df['temp_q_end']
    df = df.drop(columns=['temp_q_start', 'temp_q_end'])
    
    duplicated_chains_df = pd.concat([chained_hits, df])
    return duplicated_chains_df

def chain_hits(indexed_input_df, seq_len=None):
    '''
    Function that combines the merging process of hits into chains after receiving the components data.
    '''
    chained_hits = chain_alignment_hits(indexed_input_df)
    chained_hits = label_topology_type_of_chain(chained_hits, seq_len, seq_len)

    if not seq_len == None:
        chained_hits = update_circular_sequence_coordinates_towards_linearity(chained_hits, seq_len, seq_len)

    chained_hits = add_query_and_subject_length(chained_hits, seq_len, seq_len)

    condition1 = (chained_hits['q.start'] == chained_hits['s.start']) & (chained_hits['q.end'] == chained_hits['s.end'])
    condition2 = (chained_hits['q.start'] == chained_hits['s.end']) & (chained_hits['q.end'] == chained_hits['s.start'])
    chained_hits = chained_hits[~(condition1 | condition2)]
    
    if seq_len != None:
        chained_hits = remove_redundant_hits(chained_hits, seq_len, seq_len)
    
    #if seq_len != None:
    # Deprecated function
    #chained_hits = duplicate_duplicates(chained_hits)
    return chained_hits


def chain_self_sequence_alignment(input_file=None, max_gap=5000, scaled_gap=1, seq_len=None, is_query_circular=False, output_file='chaining_output.tsv', min_len=0, fasta_file='', blast_outfmt7=False, return_index_map=False):
    '''
    Function combining all steps for the chaining process towards duplication detection.
    '''
    
    print("Start checking input and data transformation ... ")
    start = time.time()
    
    ########################################
    ## 0. Initial checks and reading data ##
    ########################################
    
    # Checks if the sequence length is required
    if is_query_circular and seq_len==None:
        seq_len = check_sequence_length(fasta_file)
        if isinstance(seq_len, str):
            return print(seq_len)
    
    #Streamlit condition
    if isinstance(input_file, pd.DataFrame):
        alignment_coordinate_data = input_file
    # Checks and uses the input file format
    elif not blast_outfmt7:
        try:
            alignment_coordinate_data = pd.read_csv(input_file, sep='\t', header=None)
        except pd.errors.ParserError as e:
            return print("ERROR: The input data is not in the correct format (i.e., it should be a tab-delimited file containing five columns: q.start, q.end, s.start, s.end, perc. identity). Please change the --blast_outfmt7 flag or ensure the correct input data format.")
    else:
        try:
            alignment_coordinate_data = pd.read_csv(input_file, sep='\t', comment='#', header=None)[[6,7,8,9,2]]
        except KeyError:
            return print("ERROR: The input data is not in the correct format (i.e., it is not in BLAST output format 7). Please change the --blast_outfmt7 flag or ensure the correct input data format.")

    ################################################
    ## 1. Convert local alignment hit coordinates ##
    ################################################

    if is_query_circular:   
        alignment_coordinate_data = filter_multimer_hits(alignment_coordinate_data, seq_len)
    # Remove diagonal hits (i.e., q.start == s.start and q.end == s.end) - these are hits resulting from performing BLAST on a sequence to itself
    alignment_coordinate_data = alignment_coordinate_data[(alignment_coordinate_data.iloc[:, 0] != alignment_coordinate_data.iloc[:, 2]) |
                                      (alignment_coordinate_data.iloc[:, 1] != alignment_coordinate_data.iloc[:, 3])]
    try:
        alignment_coordinate_data.columns = ['q.start', 'q.end', 's.start', 's.end', 'identity']
    except ValueError:
        return print("ERROR: The input data is not in the correct format (i.e., it should be a tab-delimited file containing five columns: q.start, q.end, s.start, s.end, perc. identity or BLAST output format7). Please the --blast_outfmt7 flag or ensure the correct input data format.")
    # If no hits except diagonal, return a message
    if alignment_coordinate_data.empty:
        if output_file != '':
            empty_df = pd.DataFrame()
            empty_df.to_csv(output_file, sep='\t', index=None)
        return "No local alignment hits! Please inspect if the input data is appropiate for chaining."
    # Filter hits based on length 
    if not min_len == 0:
        alignment_coordinate_data = alignment_coordinate_data[(abs(alignment_coordinate_data['q.start'] - alignment_coordinate_data['q.end']) > min_len) |
                                          (abs(alignment_coordinate_data['s.start'] - alignment_coordinate_data['s.end']) > min_len)]
    # Return if there is only one or no hit
    if len(alignment_coordinate_data) <= 1:
        if output_file != '':
            empty_df = pd.DataFrame()
            empty_df.to_csv(output_file, sep='\t', index=None)
        return "No local alignment hits! Please inspect if the input data is appropiate for chaining."
    # Remove duplicate hits
    alignment_coordinate_data = remove_duplicate_hits(alignment_coordinate_data)
    # Add identity column where missing
    alignment_coordinate_data, alignment_coordinate_data_with_identity = add_identity_column_if_missing(alignment_coordinate_data)
    # Sort coordinates and add strand info
    alignment_coordinate_data = add_strand_and_sort_alignment_coordinates(alignment_coordinate_data)
    # Return if there is one or fewer rows
    if len(alignment_coordinate_data) <= 1:
        if output_file != '':
            empty_df = pd.DataFrame()
            empty_df.to_csv(output_file, sep='\t', index=None)
        return alignment_coordinate_data
    # Add indices and order by query
    distinct_alignment_coordinate_data_with_indices = add_indices_and_order_by_query(alignment_coordinate_data, output_file)
    # Create identity index table
    identity_index_table = create_identity_index_table(distinct_alignment_coordinate_data_with_indices, alignment_coordinate_data_with_identity)
    # Return a message if fewer than two local alignments are found
    if len(distinct_alignment_coordinate_data_with_indices) < 2:
        if output_file != '':
            empty_df = pd.DataFrame()
            empty_df.to_csv(output_file, sep='\t', index=None)
        result = "No chains have been found!"
    else:
        result = identity_index_table
    # Split query and subject data
    splitted_query_and_subject_data = split_query_and_subject(distinct_alignment_coordinate_data_with_indices)
    # Combine the resulting DataFrames and tables into a final list
    combined_list = [alignment_coordinate_data, alignment_coordinate_data_with_identity, distinct_alignment_coordinate_data_with_indices, identity_index_table]
    # Append splitted query and subject data to the combined list
    result_list = combined_list + splitted_query_and_subject_data
    
    print("Time to check input and to transform data: {}".format(time.time()-start))
    
    #########################
    ## 2. Adjacency Matrix ##
    #########################
    
    print("Start computing scaled gaps and adjacency matrix ...")
    start = time.time()
    splitted_query_data = result_list[4]
    splitted_subject_data = result_list[5]
    sorted_keys = sorted(splitted_query_data.keys())
    # Create sorted coordinate arrays based on sorted keys
    query_coordinates = [np.array(splitted_query_data[key]) for key in sorted_keys]
    subject_coordinates = [np.array(splitted_subject_data[key]) for key in sorted_keys]
    adjacency_matrix = create_adjacency_matrix(query_coordinates, subject_coordinates, max_gap, scaled_gap)
    print("Time to create adjacency matrix: {}".format(time.time()-start))
    
    ###########################
    ## 3. Extract components ##
    ###########################
    
    print("Start computing scaled gaps and adjacency matrix ...")
    start = time.time()
    components = list(extract_connected_components_in_adjacency_matrix(adjacency_matrix, sorted_keys))
    indexed_input_df = merge_component_alignment_data(result_list[2], result_list[3], components)
    print("Time to extract components from adjacency matrix: {}".format(time.time()-start))
    
    ###################
    ## 4. Chain hits ##
    ###################
    
    print("Start chaining alignments ...")
    chained_hits = chain_hits(indexed_input_df, seq_len)
    end = time.time()
    print("Time to chain alignments: {}".format(time.time()-start))
    #######################
    ## 5. Save as output ##
    #######################
    
    chained_hits["ID"] = range(1, chained_hits.shape[0]+1)
    chained_hits = chained_hits[['ID'] + [col for col in chained_hits.columns if col != 'ID']]
    
    if not output_file == '':
    
        if chained_hits.shape[0] == 0:
            empty_df = pd.DataFrame()
            empty_df.to_csv(output_file, sep='\t', index=None)
        else:
            chained_hits.to_csv(output_file, sep='\t', index=None)

    if return_index_map:
        index_map = distinct_alignment_coordinate_data_with_indices[['indices', 'q.start', 'q.end', 's.start', 's.end', 'q.strand', 's.strand']].copy()
        index_map = index_map.rename(columns={'indices': 'alignment_hit_index'})
        return chained_hits, index_map
    return chained_hits

def main():
    parser = argparse.ArgumentParser(description="Chains local alignments from self-sequence alignment (e.g., duplication detection).")
    
    parser.add_argument("module", type=str, help="Name of the module being executed.")
    parser.add_argument("-i", "--input_file", required=True, type=str, help="Input file received from 'generate_alignments' (required, i.e., tab-delimited five columns: q.start, q.end, s.start, s.end, identity). Alternatively, provide BLAST output format 7 and use --blast_outfmt7 flag).")
    parser.add_argument("-B", "--blast_outfmt7", action="store_true", default=False, help="Indicates if the input file is BLAST output format 7 (Default: False).")
    parser.add_argument("-G", "--max_gap", type=int, default=5000, help="Maximum gap size between alignment hits for chaining (default: 5000).")
    parser.add_argument("-SG", "--scaled_gap", type=float, default=1.0, help="Minimum scaled gap between alignment hits for chaining (Default: 1.0).")
    parser.add_argument("-Q", "--is_query_circular", action="store_true", default=False, help="Indicates if the query sequence has a circular sequence topology (Default: False).")
    parser.add_argument("-L", "--sequence_length", type=int, default=None, help="Size of the sequence (is required with circular sequence topology, or, otherwise, provide fasta file (i.e., using --fasta_file)) (Default: None).")
    parser.add_argument("-f", "--fasta_file", type=str, help="Fasta file to read out the sequence length. Required if the sequence topology is circular and --sequence_length is not provided manually.")
    parser.add_argument("-o", "--output_file", type=str, default='chaining_output.tsv', help="Filename of the chaining output file (Default: chaining_output.tsv).")
    parser.add_argument("-ml", "--min_length", type=int, default=200, help="Minium length of alignment hits for chaining (default: 200).")
    args = parser.parse_args()
    
    start = time.time()
    print("Starting to chain self-sequence alignments, for example, towards duplication detection ...")
    print("\n")
    print("Module {} will use the following parameters:".format(args.module))
    print("Input alignment coordinates file: {}".format(args.input_file))
    print("Input file is BLAST ouput format: {}".format(args.blast_outfmt7))
    print("Circular sequence topology (query): {}".format(args.is_query_circular))
    print("Sequence length: {}".format(args.sequence_length))
    print("FASTA file: {}".format(args.fasta_file))
    print("Maximum gap size [bp]: {}".format(args.max_gap))
    print("Scaled gap: {}".format(args.scaled_gap))
    print("Minimum alignment length [bp]: {}".format(args.min_length))
    
    print("Output: {}".format(args.output_file))
    print("\n")
    
    chain_self_sequence_alignment(
        input_file=args.input_file,
        max_gap=args.max_gap,
        scaled_gap=args.scaled_gap,
        seq_len=args.sequence_length,
        is_query_circular=args.is_query_circular,
        output_file=args.output_file,
        min_len=args.min_length,
        blast_outfmt7=args.blast_outfmt7,
        fasta_file=args.fasta_file 
    )
    
    print("Total time to run module chain_self_alignments.py: {}".format(round(time.time()-start, 2)))  
    
    return 

if __name__ == "__main__":
    main()
    
