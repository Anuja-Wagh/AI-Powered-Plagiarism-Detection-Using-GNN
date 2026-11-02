# AI-Powered Multilingual Plagiarism Detection Tool

A web application that checks documents for plagiarism across multiple languages, using graph neural networks and knowledge-graph techniques. This is an academic project (B.E. Computer Engineering) and is still under development.

## Features
- Upload documents (text, PDF, Word) and get a plagiarism percentage
- Highlighted matching sentences with a match type (copied, translated, paraphrased, similar idea)
- Multilingual support: English, Spanish, French, German, Arabic
- AI-generated text indicator (a hint, not proof)
- Downloadable reports and a knowledge graph view
- User sign-in, with each user's documents kept private

## Tech Stack
- **Frontend:** React (Vite)
- **Backend:** FastAPI, MySQL
- **AI:** PyTorch Geometric, Hugging Face multilingual embeddings
- **Deployment:** Docker Compose

## Getting Started
```bash
cd docker
cp .env.example .env     # then set a strong JWT_SECRET
docker compose up --build
```
Open http://localhost:3000. The first analysis downloads the AI models, which takes a few minutes.

## Status
Work in progress. Results should be treated as an indication, not final proof of plagiarism.

## Author
Anuja Wagh
