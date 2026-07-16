# Willey Revise Experiment Lessons

- Symptom: Server GAT run failed at import because torch_geometric was unavailable in Cray Python. Cause: PyG was installed in Colab/local notebook assumptions but not on the HPC user environment. Fix: installed torch-geometric==2.7.0 with /opt/cray/pe/python/3.11.7/bin/python -m pip install --user torch-geometric and verified GATConv import before Slurm submission. Prevention: run a dependency preflight for every notebook converted to a server script.
- Symptom: A Slurm submit command using $(sbatch ...) was interpreted by local PowerShell instead of the remote shell. Cause: local double-quoted SSH command allowed PowerShell command substitution parsing. Fix: submitted with a simple remote command without $() substitution. Prevention: avoid shell command substitution in PowerShell SSH strings, or escape $ explicitly.
- Symptom: Notebook-derived scripts can fail on display(...) outside Jupyter. Cause: display is a notebook built-in, not defined in plain Python. Fix: added a small fallback display = print shim in the import cell. Prevention: include a notebook-to-script compatibility shim before running notebooks as Slurm scripts.
# Lessons

- Symptom: Running the NSGA complexity cell with the default python failed because the login environment had no python command and system python3 lacked pandas/matplotlib/pymoo.
  Likely cause: The project depends on the newer server Python stack, available as python3.11, while /usr/bin/python3 is Python 3.6 with minimal packages.
  Final fix/workaround: Execute the notebook-derived complexity runner with python3.11 from /home/b5by/zhirong.b5by/work/willey revise, define the Stage-2 arrays first, then run the final cell with MPLBACKEND=Agg.
  Prevention note: For future Isambard runs in this project, check python3.11 package availability first and avoid relying on the bare python command.
- Symptom: The initial NSGA complexity plot was not persuasive because it used only selected candidates (M<=187) and showed mostly linear end-to-end runtime.
  Likely cause: The experiment measured a small final candidate set rather than the two-stage framework at scale; vectorized objective evaluation and moderate population sizes hid the non-dominated sorting term.
  Final fix/workaround: Replaced it with a stage-wise NSGA scalability experiment: synthetic Stage-1 N scaling, Stage-2 per-generation M/P/G scaling, and component-wise profiling of repair+evaluation, non-dominated sorting, and crowding distance.
  Prevention note: For reviewer-facing scalability claims, report staged/component results and fitted log-log trends rather than only one end-to-end runtime curve.
