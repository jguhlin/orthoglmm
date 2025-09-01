
# Use a base image with Python and common build tools
FROM python:3.12-slim

# Set the working directory
WORKDIR /app

# Install curl and other dependencies for pixi
RUN apt-get update && apt-get install -y curl && rm -rf /var/lib/apt/lists/*

# Install pixi
RUN curl -fsSL https://pixi.sh/install.sh | bash
ENV PATH="/root/.pixi/bin:${PATH}"

# Copy the project files into the container
COPY . .

# Install project dependencies using pixi
# This will read the pixi.toml and pixi.lock file
RUN pixi install

# Define the entrypoint for the container
# This makes the container executable, running the pipeline script
ENTRYPOINT ["pixi", "run", "python", "orthoglmm/pipeline.py"]
