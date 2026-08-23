# NEXUS FaceLab

AI face-swap web app designed for deployment with GitHub + Render.

## Architecture

Browser/App → Render → Replicate Face Swap API

## Deploy

1. Push this repository to GitHub.
2. Create a Web Service on Render and connect the GitHub repository.
3. Render will use `render.yaml` / `Procfile`.
4. Add the environment variable:
   `REPLICATE_API_TOKEN`
5. Deploy.

Never commit the Replicate API token to GitHub.
