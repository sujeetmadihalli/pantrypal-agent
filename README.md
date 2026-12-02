---
title: PantryPal Multi-Agent Meal Planner
emoji: "\U0001F373"
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: 5.29.0
app_file: app.py
pinned: false
---

# PantryPal: Multi-Agent Recipe & Meal Planner

Gradio deployment of PantryPal (`app_v2`) for MSAI 633 Project 5.

## Architecture Overview
- **Planner (`planner_node`):** Extracts structured meal intent (`MealRequestState`), saves/retrieves long-term user preferences and allergies, and builds a 1 to 3 step execution plan.
- **Specialized Executors:**
  - `recipe_specialist_agent`: Fetches canonical recipes from TheMealDB.
  - `measurement_converter_agent`: Converts cooking units (`cups`, `grams`, `oz`, `ml`, `tbsp`, `tsp`).
  - `culinary_tips_agent`: Searches cooking tips and dietary substitutions, wrapped in an online **Reflexion** loop (`Evaluator` + `Self-Reflection` + retry).
- **Guarded Synthesizer (`finish_node_v2`):** Enforces memory/allergy rules, addresses contradictory or impossible inputs upfront, and asks clarifying questions for vague prompts.

## Deploy to Hugging Face Spaces (Free CPU Basic Tier)
1. Create a new Space on [Hugging Face Spaces](https://huggingface.co/spaces) with SDK set to **Gradio** (CPU Basic, free tier).
2. Connect this GitHub repository (or push `app.py`, `requirements.txt`, and `README.md` to the Space repo).
3. In the Space's **Settings -> Variables and secrets**, add:
   - `GOOGLE_API_KEY` (required)
   - `LANGCHAIN_API_KEY` (optional, enables LangSmith tracing)
4. Once the Space finishes building, open its public URL from any device to test live interactions.

## Run Locally
```bash
pip install -r requirements.txt
export GOOGLE_API_KEY="your_key_here"
python app.py
```
