# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Machine learning pipeline to identify and prioritize tree planting sites in Quebec City using aerial imagery and open geospatial data. Python 3.11+ (developed on 3.13 in PyCharm).

## Commands

```bash
pip install -r requirements.txt   # install dependencies
python main.py                    # run the project
```

## Structure

The project is intentionally minimal: a single `main.py` script, `requirements.txt`, and a `data/` folder. The contents of `data/` are gitignored (only `.gitkeep` is tracked). Keep additions simple and only add structure when it is needed.
