ps -p 554 -o pid,stat,pcpu,pmem,etime,wchan:30,args
readlink /proc/554/fd/1
cat /proc/554/io
ls -l /workspace/run032-cache.log /workspace/run032-venv
/opt/run032-venv/bin/python -c 'import sys; print(sys.prefix); import datasets; print("DATASETS_IMPORT_OK")'
