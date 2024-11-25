FROM python:3.11-slim

# Copying project files to the image
WORKDIR /m1
COPY . .

# Installing requirements
RUN pip install -r requirements.txt

# Start the Jupyter notebooks on port 8888
WORKDIR /m1/notebooks
CMD ["jupyter", "notebook", "--port=8888", "--no-browser", "--ip=0.0.0.0", \
    "--allow-root", "--NotebookApp.token=''"]
