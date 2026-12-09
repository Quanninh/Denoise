#!/usr/bin/env bash
# %%bash (Uncomment if running inside a Jupyter / Google Colab cell)

set -e # Exit immediately on error

# ==============================================================================
# CONFIGURATION
# ==============================================================================
# Set your target directory (e.g., Google Drive or local SSD)
BASE_DIR="/content/drive/MyDrive/DNS_Data"

# Destination directories
CLEAN_DIR="$BASE_DIR/clean_fullband"
NOISE_DIR="$BASE_DIR/noise_fullband"
DEV_DIR="$BASE_DIR/dev_testset"
RIR_DIR="$BASE_DIR/impulse_responses"
TEMP_RAW_DIR="$BASE_DIR/raw_downloads"

# Set to "true" to delete each .tar.bz2 file after extraction to save ~550 GB of disk space
DELETE_ARCHIVE_AFTER_EXTRACT=true

AZURE_URL="https://dns4public.blob.core.windows.net/dns4archive/datasets_fullband"

# ==============================================================================
# DATASET BLOB LIST
# (Comment out any files or language sets you do not need)
# ==============================================================================
BLOB_NAMES=(
    # --- Clean Speech (VocalSet & Emotional) ---
    "clean_fullband/datasets_fullband.clean_fullband.VocalSet_48kHz_mono_000_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.emotional_speech_000_NA_NA.tar.bz2"

    # --- Clean Speech (French: 000 - 008) ---
    "clean_fullband/datasets_fullband.clean_fullband.french_speech_000_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.french_speech_001_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.french_speech_002_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.french_speech_003_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.french_speech_004_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.french_speech_005_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.french_speech_006_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.french_speech_007_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.french_speech_008_NA_NA.tar.bz2"

    # --- Clean Speech (German: 000 - 042) ---
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_000_0.00_3.47.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_001_3.47_3.64.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_002_3.64_3.74.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_003_3.74_3.81.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_004_3.81_3.86.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_005_3.86_3.91.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_006_3.91_3.96.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_007_3.96_4.00.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_008_4.00_4.04.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_009_4.04_4.08.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_010_4.08_4.12.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_011_4.12_4.16.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_012_4.16_4.21.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_013_4.21_4.26.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_014_4.26_4.33.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_015_4.33_4.43.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_016_4.43_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_017_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_018_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_019_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_020_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_021_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_022_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_023_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_024_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_025_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_026_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_027_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_028_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_029_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_030_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_031_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_032_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_033_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_034_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_035_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_036_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_037_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_038_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_039_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_040_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_041_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.german_speech_042_NA_NA.tar.bz2"

    # --- Clean Speech (Italian: 000 - 005) ---
    "clean_fullband/datasets_fullband.clean_fullband.italian_speech_000_0.00_3.98.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.italian_speech_001_3.98_4.21.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.italian_speech_002_4.21_4.40.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.italian_speech_003_4.40_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.italian_speech_004_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.italian_speech_005_NA_NA.tar.bz2"

    # --- Clean Speech (Read Speech: 000 - 039) ---
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_000_0.00_3.75.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_001_3.75_3.88.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_002_3.88_3.96.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_003_3.96_4.02.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_004_4.02_4.06.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_005_4.06_4.10.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_006_4.10_4.13.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_007_4.13_4.16.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_008_4.16_4.19.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_009_4.19_4.21.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_010_4.21_4.24.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_011_4.24_4.26.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_012_4.26_4.29.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_013_4.29_4.31.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_014_4.31_4.33.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_015_4.33_4.35.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_016_4.35_4.38.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_017_4.38_4.40.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_018_4.40_4.42.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_019_4.42_4.45.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_020_4.45_4.48.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_021_4.48_4.52.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_022_4.52_4.57.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_023_4.57_4.67.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_024_4.67_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_025_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_026_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_027_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_028_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_029_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_030_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_031_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_032_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_033_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_034_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_035_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_036_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_037_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_038_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.read_speech_039_NA_NA.tar.bz2"

    # --- Clean Speech (Russian: 000 - 001) ---
    "clean_fullband/datasets_fullband.clean_fullband.russian_speech_000_0.00_4.31.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.russian_speech_001_4.31_NA.tar.bz2"

    # --- Clean Speech (Spanish: 000 - 008) ---
    "clean_fullband/datasets_fullband.clean_fullband.spanish_speech_000_0.00_4.09.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.spanish_speech_001_4.09_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.spanish_speech_002_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.spanish_speech_003_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.spanish_speech_004_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.spanish_speech_005_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.spanish_speech_006_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.spanish_speech_007_NA_NA.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.spanish_speech_008_NA_NA.tar.bz2"

    # --- Clean Speech (VCTK 48kHz: 000 - 004) ---
    "clean_fullband/datasets_fullband.clean_fullband.vctk_wav48_silence_trimmed_000.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.vctk_wav48_silence_trimmed_001.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.vctk_wav48_silence_trimmed_002.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.vctk_wav48_silence_trimmed_003.tar.bz2"
    "clean_fullband/datasets_fullband.clean_fullband.vctk_wav48_silence_trimmed_004.tar.bz2"

    # --- Noise (AudioSet: 000 - 006) ---
    "noise_fullband/datasets_fullband.noise_fullband.audioset_000.tar.bz2"
    "noise_fullband/datasets_fullband.noise_fullband.audioset_001.tar.bz2"
    "noise_fullband/datasets_fullband.noise_fullband.audioset_002.tar.bz2"
    "noise_fullband/datasets_fullband.noise_fullband.audioset_003.tar.bz2"
    "noise_fullband/datasets_fullband.noise_fullband.audioset_004.tar.bz2"
    "noise_fullband/datasets_fullband.noise_fullband.audioset_005.tar.bz2"
    "noise_fullband/datasets_fullband.noise_fullband.audioset_006.tar.bz2"

    # --- Noise (FreeSound: 000 - 001) ---
    "noise_fullband/datasets_fullband.noise_fullband.freesound_000.tar.bz2"
    "noise_fullband/datasets_fullband.noise_fullband.freesound_001.tar.bz2"

    # --- Dev Test Set & RIR ---
    "datasets_fullband.dev_testset_000.tar.bz2"
    "datasets_fullband.impulse_responses_000.tar.bz2"
)

# ==============================================================================
# 1. CREATE DIRECTORIES
# ==============================================================================
echo "Creating target directories..."
mkdir -p "$CLEAN_DIR"
mkdir -p "$NOISE_DIR"
mkdir -p "$DEV_DIR"
mkdir -p "$RIR_DIR"
mkdir -p "$TEMP_RAW_DIR"

# ==============================================================================
# 2. DOWNLOAD & EXTRACT PER BLOB
# ==============================================================================
TOTAL_FILES=${#BLOB_NAMES[@]}
CURRENT=0

for BLOB in "${BLOB_NAMES[@]}"; do
    CURRENT=$((CURRENT + 1))
    URL="$AZURE_URL/$BLOB"
    FILENAME=$(basename "$BLOB")
    LOCAL_ARCHIVE="$TEMP_RAW_DIR/$FILENAME"

    # Determine extract target directory
    if [[ "$BLOB" == clean_fullband/* ]]; then
        TARGET_EXTRACT_DIR="$CLEAN_DIR"
    elif [[ "$BLOB" == noise_fullband/* ]]; then
        TARGET_EXTRACT_DIR="$NOISE_DIR"
    elif [[ "$BLOB" == *dev_testset* ]]; then
        TARGET_EXTRACT_DIR="$DEV_DIR"
    elif [[ "$BLOB" == *impulse_responses* ]]; then
        TARGET_EXTRACT_DIR="$RIR_DIR"
    else
        TARGET_EXTRACT_DIR="$BASE_DIR"
    fi

    echo "------------------------------------------------------------------"
    echo "[$CURRENT/$TOTAL_FILES] Downloading: $FILENAME"
    echo "  Target: $TARGET_EXTRACT_DIR"

    # Download with resume capability
    curl -C - --retry 3 --retry-delay 5 -L "$URL" -o "$LOCAL_ARCHIVE"

    echo " -> Extracting $FILENAME..."
    # -j = bzip2 decompress, -x = extract, -f = file, -C = target dir
    tar -xjf "$LOCAL_ARCHIVE" -C "$TARGET_EXTRACT_DIR"

    # Remove archive file to save space if enabled
    if [ "$DELETE_ARCHIVE_AFTER_EXTRACT" = true ]; then
        echo " -> Deleting archive $FILENAME to free space..."
        rm -f "$LOCAL_ARCHIVE"
    fi
done

# ==============================================================================
# 3. UNPACK NESTED .TAR FILES
# ==============================================================================
echo "------------------------------------------------------------------"
echo "Checking for and unpacking nested .tar files..."

find "$CLEAN_DIR" "$NOISE_DIR" "$DEV_DIR" "$RIR_DIR" -type f -name "*.tar" -exec sh -c '
    for tarball do
        dest_dir="$(dirname "$tarball")"
        echo " -> Unpacking nested $(basename "$tarball")..."
        tar -xf "$tarball" -C "$dest_dir" && rm -f "$tarball"
    done
' sh {} +

# Clean up temporary downloads directory
rmdir "$TEMP_RAW_DIR" 2>/dev/null || true

# ==============================================================================
# 4. VERIFICATION
# ==============================================================================
echo "=================================================================="
echo "Extraction Complete! Verifying results..."
echo "Total clean speech files:"
find "$CLEAN_DIR" -type f -name "*.wav" | wc -l

echo "Total noise files:"
find "$NOISE_DIR" -type f -name "*.wav" | wc -l

echo "Total dev testset files:"
find "$DEV_DIR" -type f -name "*.wav" | wc -l

echo "Total impulse response files:"
find "$RIR_DIR" -type f -name "*.wav" | wc -l
echo "=================================================================="