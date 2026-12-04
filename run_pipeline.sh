#!/usr/bin/env bash
# Rebuild every dataset the app uses from the raw workbook (about 30 seconds).
set -e
cd "$(dirname "$0")"
python src/01_clean.py
python src/02_bot_filter.py
python src/03_model.py
python src/04_profiles.py
python src/05_export_app_data.py
