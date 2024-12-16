
# M1 Coursework
This README contains instructions on how to setup and run the M1 coursework project.

## Installation
Build the Docker image from the root of the repository:
```bash
docker build -t m1 .
```

Start the Docker container and expose port 8888 to access the notebooks for tasks 1-5:
```bash
docker run -p 8888:8888 m1
```

- Access localhost:8888 on a web browser to access the Jupyter server containing the notebooks.


## Autogeneration Tools Declaration
ChatGPT assisted in the development this project by helping to create aesthetic plots and figures presented in the task notebooks.