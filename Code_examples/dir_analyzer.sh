#!/opt/homebrew/bin/bash

####################################################################################################
# Script Name: dir_analyzer.sh
# Author: Falk Herwig with the help of OpenAI via ChatGPT4
# Date: Sep 20, 2023
# Modified: Nov 17, 2025 - Added cross-platform support for macOS and Linux
#
# Purpose:
# This script is designed to analyze the sizes of directories within the current directory and 
# identify those that exceed a specified size threshold. It leverages caching to avoid redundant 
# size calculations for directories that haven't changed significantly since the last run.
#
# Usage:
# ./dir_analyzer.sh [LIMIT_SIZE] [NUM_THREADS] 
# - LIMIT_SIZE: The size threshold above which directories will be reported. Accepts values like 2G, 500M, etc.
# - NUM_THREADS: Number of threads to use with GNU parallel for concurrent directory size calculations.
# See the help (-h) for complete list of options.
#
# Strategy and Assumptions:
# - The script uses a caching mechanism to store previously calculated directory sizes and inode counts.
# - Directories are re-evaluated only if their inode count changes by more than 10% since the last run.
# - It's assumed that small changes in directory size (less than 10%) are not significant and can be ignored.
# - The cache is stored in a file named 'dir_sizes.db' in the current directory.
#
# Implementation Notes:
# - Requires a system with the GNU parallel module loaded for efficient parallel processing.
# - It also checks for write permissions in the current directory to ensure the database file can be updated.
# - Directory sizes are reported in a human-readable format (e.g., 2.1 GB).
# - The script is analysis only directories owned by the user executing the script or by the user specified 
#   in the command line agument
# - Dirs owned by other users are not updated in the database
#
# Dependencies:
# - GNU parallel: Used for concurrent directory size calculations.
# - bc: Used for floating-point arithmetic operations.
# - realpath: Used to resolve symbolic links.
# - stat: Used to determine the owner of a directory.
# - du: Used to determine the size of a directory.
# - find: Used to determine the number of files in a directory.
# - wc: Used to count the number of lines in the output of the find command.
# - cut: Used to extract fields from the output of the du command.
# - seq: Used to generate a list of task IDs for GNU parallel.
# - id: Used to check if a user exists.
# - module: Used to load the GNU parallel module if not already loaded.
# - printf: Used to format the output.
#
# Limitations:
# - Assumes that the directory structure and file count are the primary indicators of size changes. Other 
#   factors like file content changes without a change in file count are not considered.
####################################################################################################

# Detect operating system
OS_TYPE=$(uname -s)
case "$OS_TYPE" in
    Linux*)
        STAT_CMD="stat -c '%U'"
        ;;
    Darwin*)
        STAT_CMD="stat -f '%Su'"
        ;;
    *)
        echo "Warning: Unsupported OS type: $OS_TYPE. Assuming Linux syntax."
        STAT_CMD="stat -c '%U'"
        ;;
esac

# Initialize variables
THREADS=8          # Default number of threads
BATCH_SIZE=100     # Default number of directories to process in each batch
                   # BATCH_SIZE should be a multiple of THREADS for best performance
LIMIT_SIZE="10G"   # Default size limit
VERBOSE=false      # Default verbosity
USERNAME=$(whoami) # Get the username of the user executing the script

# Help function
display_help() {
    echo "Usage: $0 [OPTION]..."
    echo "Analyze directory sizes and cache results for faster subsequent runs."
    echo
    echo "  -l, --limit SIZE      set the size limit (e.g., 2G, 500M, 2TB). Directories larger than this size will be displayed (default: 10G)."
    echo "  -t, --threads NUM     set the number of threads for parallel processing (default: 4)."
    echo "  -b, --batch-size NUM  Set the number of directories to process in each batch (default: 100)."
    echo "  -v, --verbose         display verbose output."
    echo "  -h, --help            display this help and exit."
    echo
    echo "The caching mechanism relies on a database file named 'dir_sizes_db'."
    echo "This file is located in the current directory."
    echo "If deleted, directory sizes will be regenerated on the next run."
    echo
    echo "The output provides a table of directories larger than the LIMIT_SIZE, followed by"
    echo "the combined size of the remaining directories that are smaller than the LIMIT_SIZE."
}

determine_unit() {
    local size_kb=$1
    if [ "$size_kb" -lt $((1024*1024/10)) ]; then
        UNIT="MB"
        DIVISOR=1024
    elif [ "$size_kb" -lt $((1024*1024*1024/5)) ]; then
        UNIT="GB"
        DIVISOR=$((1024*1024))
    else
        UNIT="TB"
        DIVISOR=$((1024*1024*1024))
    fi
}

# Parse command line arguments
while [[ "$#" -gt 0 ]]; do
    case $1 in
        -l|--limit) LIMIT_SIZE="$2"; shift ;;
        -t|--threads) THREADS="$2"; shift ;;
        -b|--batch-size) BATCH_SIZE="$2"; shift ;;
        -u|--user) USERNAME="$2"; shift ;;
        -v|--verbose) VERBOSE=true ;;
        -h|--help) display_help; exit 0 ;;
        *) echo "Unknown parameter passed: $1"; display_help; exit 1 ;;
    esac
    shift
done

# Check if the specified username exists
if id "$USERNAME" &>/dev/null; then
    [ $VERBOSE = true ] && echo "Username $USERNAME exists."
else
    echo "Warning: Username $USERNAME does not exist."
fi

# Check for Bash version
if ((BASH_VERSINFO[0] < 4)); then
    echo "This script requires Bash version 4 or higher."
    exit 1
fi

# Load the gnu-parallel module if not already loaded (only on HPC systems with module command)
if command -v module > /dev/null 2>&1; then
    if ! module list 2>&1 | grep -q -E "gnu-parallel|gnuparallel"; then
        # Load the gnu-parallel module
        if [[ $(hostname) == *"nia"* ]]; then
            module load gnu-parallel
        elif [[ $(hostname) == *"frontera"* ]]; then
            module load gnuparallel
        else
            [ $VERBOSE = true ] && echo "Note: Module command available but not loading parallel (assuming already installed)"
        fi
    fi
else
    [ $VERBOSE = true ] && echo "Note: Running on non-HPC system (no module command). Parallel should be installed via package manager."
fi

# Check for required commands
required_commands=("du" "find" "parallel")
for cmd in "${required_commands[@]}"; do
  if ! command -v "$cmd" > /dev/null 2>&1; then
    echo "Error: The command '$cmd' is required but not found. Please install it and try again."
    exit 1
  fi
done

# Check if the current directory is writable
if [[ ! -w $(pwd) ]]; then
    echo "Error: The current directory is not writable. Please move to a directory where you have write permissions to run the script. You can't write to home from a batch processing node"
    exit 1
fi

# Parse the limit size argument to extract the value and unit
VALUE=${LIMIT_SIZE%[GMKT]*}
UNIT=${LIMIT_SIZE#"$VALUE"}

# Convert the limit size to kilobytes based on the provided unit
case $UNIT in
    G)
        LIMIT_SIZE_KILOBYTES=$((VALUE * 1024 * 1024))
        ;;
    M)
        LIMIT_SIZE_KILOBYTES=$((VALUE * 1024))
        ;;
    T)
        LIMIT_SIZE_KILOBYTES=$((VALUE * 1024 * 1024 * 1024))
        ;;
    K)
        LIMIT_SIZE_KILOBYTES=$VALUE
        ;;
    *)
        echo "Invalid unit in LIMIT_SIZE. Please use G, M, T, or K."
        exit 1
        ;;
esac

# Database file name
DB_FILE="dir_sizes.db"

# Check if the database file exists
if [[ ! -f $DB_FILE ]]; then
    touch $DB_FILE
fi

# Read the database into an associative array
declare -A db_entries
while IFS="|" read -r dir size inodes owner; do
    # Check if the directory exists
    if [ -e "$dir" ]; then
        # Check if it's a symbolic link
        if [ -L "$dir" ]; then
            # Check if the symbolic link resolves
            if realpath "$dir" &>/dev/null; then
                echo "Info: Directory '$dir' is a symbolic link that resolves to $(realpath "$dir")."
            else
                echo "Warning: Directory '$dir' is a symbolic link that does not resolve."
                continue
            fi
        fi
        # Check if size is an integer and greater than zero, and inodes is a non-negative integer
        if [[ "$size" =~ ^[1-9][0-9]*$ ]] && [[ "$inodes" =~ ^[0-9]+$ ]] && id "$owner" &>/dev/null; then
            db_entries["$dir"]="$size|$inodes|$owner"
        else
            echo "Warning: Skipping corrupted entry for directory '$dir' in database."
            echo "Size: '$size', Inodes: '$inodes', Username: '$owner'"
        fi
    else
        echo "Warning: Directory '$dir' listed in the database does not exist."
    fi
done < $DB_FILE

# Create an empty list to store directories needing processing
dirs_to_process=()

# First loop: 
echo "Checking if the inode count has changed by more than 10% for dirs in the database."
echo "This will be done in parallel but may still take a moment ..."
## Function to be used by parallel for inode count and comparison
check_inode_change() {
    local dir=$1
    local db_inode=$2
    local current_inodes
    current_inodes=$(find "$dir" -type f | wc -l)
    if [[ $current_inodes -lt $((db_inode*9/10)) || $current_inodes -gt $((db_inode*11/10)) ]]; then
        echo "$dir|$current_inodes"
    fi
}
export -f check_inode_change
## Prepare the input for parallel, only consider entries that are not owned by $USERNAME
input_for_parallel=()
for dir in "${!db_entries[@]}"; do
    db_inodes=$(echo "${db_entries["$dir"]}" | cut -d'|' -f2)
    owner=$(echo "${db_entries["$dir"]}" | cut -d'|' -f3)
    [ $VERBOSE = true ] && echo "dir: $dir db_inodes: $db_inodes owner: $owner"
    if [ "$owner" == "$USERNAME" ] && [ -n "$dir" ]; then
        input_for_parallel+=("$dir|$db_inodes")
    fi
done
[ $VERBOSE = true ] && { echo -n "input_for_parallel inode count: "; echo "${input_for_parallel[@]}" ; }

## Use parallel to determine new inode counts
### Filter out empty strings from input_for_parallel
filtered_input_for_parallel=()
for element in "${input_for_parallel[@]}"; do
    if [ -n "$element" ]; then  # Check if the element is non-empty
        filtered_input_for_parallel+=("$element")
    fi
done
### Now use filtered_input_for_parallel in the parallel command
if [ ${#filtered_input_for_parallel[@]} -gt 0 ]; then
    parallel_output=$(printf "%s\n" "${filtered_input_for_parallel[@]}" | parallel -j "$THREADS" --colsep '\|' check_inode_change)
else
    parallel_output=""
fi
[ $VERBOSE = true ] && echo "parallel_output:" "$parallel_output"

## Process parallel output and update dirs_to_process
while IFS='|' read -r dir current_inodes; do
    if [ -n "$dir" ]; then  # Check if dir is non-empty
        [ $VERBOSE = true ] && echo "Adding $dir in loop 1"
        [ $VERBOSE = true ] && echo "current_inodes: $current_inodes"
        dirs_to_process+=("$dir|$USERNAME")
    fi
done <<< "$parallel_output"
echo "Found ${#dirs_to_process[@]} directories that need size update in database"

echo "Now checking if there are new directories that need to be added to the database"
# Second loop: check if a new directory is not in the db
for dir in */; do
    dir=${dir%/}                               # Remove trailing slash if it exists
    if [ -d "$dir" ] && [ ! -L "$dir" ]; then  # Check if it's a directory and not a symbolic link
        if [[ ! ${db_entries["$dir"]} ]]; then
            owner=$(eval "$STAT_CMD \"$dir\"")
            if [ $owner == $USERNAME ]; then   # only add dirs owned by $USERNAME
                [ $VERBOSE = true ] && echo "Adding $dir in loop 2"
                dirs_to_process+=("$dir|$owner")
            fi
        fi
    fi
done
echo "Total number of dirs that need size update:" "${#dirs_to_process[@]}"

# Use parallel to process the directories
process_dir() {
    IFS='|' read -r dir owner <<< "$1"
    size=$(du -s "$dir" | cut -f1)
    inodes=$(find "$dir" -type f | wc -l)
    echo "$dir|$size|$inodes|$owner"
}
export -f process_dir

[ "$VERBOSE" = true ] && echo "Processing ${#dirs_to_process[@]} directories..."
if [ ${#dirs_to_process[@]} -gt 0 ]; then
    # Split the directories into batches
    total_dirs=${#dirs_to_process[@]}
    batches=$(( (total_dirs + BATCH_SIZE - 1) / BATCH_SIZE ))
    [ "$VERBOSE" = true ] && echo batches: "$batches" total_dirs: "$total_dirs" 
    # Process each batch
    for (( batch=0; batch<"$batches"; batch++ )); do
        # Find the start and end indices for the current batch
        [ "$VERBOSE" = true ] && echo Processing batch $batch
        start=$(( batch * BATCH_SIZE ))
        end=$(( start + BATCH_SIZE - 1 ))
        [ $end -ge "$total_dirs" ] && end=$(( total_dirs - 1 ))
        # Run the current batch in parallel
        current_batch=("${dirs_to_process[@]:$start:$BATCH_SIZE}")
        [ "$VERBOSE" = true ] && echo "current_batch:" "${current_batch[@]}"
        parallel_output=$(printf "%s\n" "${current_batch[@]}" | parallel -j "$THREADS" process_dir)
        [ "$VERBOSE" = true ] && (echo "parallel_output:" ;echo "$parallel_output")
        # Process parallel output and update db_entries
        while IFS='|' read -r dir size inodes owner; do
            # Check if the directory exists, is not a symbolic link, and is not malformed (e.g., not empty)
            if [[ -d "$dir" && ! -L "$dir" && -n "$dir" ]]; then
                db_entries["$dir"]="$size|$inodes|$owner"
            else
                echo "Warning: Directory '$dir' either does not exist, is a symbolic link, or is malformed. Skipping."
            fi
        done <<< "$parallel_output"
    done
fi

if [ $VERBOSE = true ]; then
    echo; echo "db_entries:"
    for key in "${!db_entries[@]}"; do
    echo "$key: ${db_entries[$key]}"
    done
fi
[ $VERBOSE = true ] && echo now writing to file

# Truncate or empty the file named by $DB_FILE
: > "$DB_FILE" 
for dir in "${!db_entries[@]}"; do
    # Update the database file
    echo "$dir|${db_entries["$dir"]}" >> "$DB_FILE"
done

# Preparing and printing report
echo; echo "Directories larger than $LIMIT_SIZE owned by $USERNAME:"; echo
for dir in "${!db_entries[@]}"; do
    IFS='|' read -r size inodes owner <<< "${db_entries["$dir"]}"
    if [ "$size" -gt "$LIMIT_SIZE_KILOBYTES" ] && [ "$owner" == "$USERNAME" ]; then
        determine_unit "$size"
        adjusted_size=$(echo "scale=1; $size / $DIVISOR" | bc)
        printf "%5.1f %s\t%s\n" "$adjusted_size" "$UNIT" "$dir"
    fi
done

# Initialize variables for the four categories
total_size_user_below_limit=0
total_size_user_above_limit=0
total_size_others_below_limit=0
total_size_others_above_limit=0

# Loop through all directories in the database
for dir in "${!db_entries[@]}"; do
    IFS='|' read -r size inodes owner <<< "${db_entries["$dir"]}"
    
    if [ "$size" -le "$LIMIT_SIZE_KILOBYTES" ]; then
        if [ "$owner" == "$USERNAME" ]; then
            total_size_user_below_limit=$((total_size_user_below_limit + size))
        else
            total_size_others_below_limit=$((total_size_others_below_limit + size))
        fi
    else
        if [ "$owner" == "$USERNAME" ]; then
            total_size_user_above_limit=$((total_size_user_above_limit + size))
        else
            total_size_others_above_limit=$((total_size_others_above_limit + size))
        fi
    fi
done

# Generate the report
echo
echo "Report: (Sizes of directories not owned by $USERNAME have not been updated.)"
echo "-------"
for category in "total_size_user_below_limit" "total_size_user_above_limit" "total_size_others_below_limit" "total_size_others_above_limit"; do
    determine_unit "${!category}"
    adjusted_size=$(echo "scale=1; ${!category} / $DIVISOR" | bc)
    printf "%-45s %5.1f %s\n" "Total size ${category/_limit/} $LIMIT_SIZE:" "$adjusted_size" "$UNIT"
done