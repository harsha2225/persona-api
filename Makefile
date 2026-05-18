SHELL=/usr/bin/env bash
CONDA_ENV=persona-api

install:
	conda env remove -n ${CONDA_ENV}
	conda env create -f environment.yml -n ${CONDA_ENV}
ifeq (${UNAME},Linux)
	conda run -n ${CONDA_ENV} pip install "minicheck[llm] @ git+https://github.com/Liyan06/MiniCheck.git@main"
	conda install -y faiss-gpu==1.8.0 -n ${CONDA_ENV}
else
	conda install -y conda-forge::faiss-cpu==1.8.0 -n ${CONDA_ENV}
endif

start-servers:
	scripts/start_servers.sh

stop-servers:
	scripts/stop_servers.sh
