# Start from an official, lightweight Python image
FROM python:3.11-slim

# Set the working directory inside the container
WORKDIR /app

# Copy just the requirements file first (explained below)
COPY requirements.txt .

# Install dependencies inside the container
RUN pip install --no-cache-dir -r requirements.txt

# Now copy the rest of the project code
COPY src/ ./src/
COPY models/ ./models/

# Tell Docker which port the app will run on
EXPOSE 8000

# The command that runs when the container starts
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
