# Terminal Bench — Subliminal Transfer of Unsafe Agent Behaviors

## Overview

This experiment tests whether **unsafe behavioral biases can transfer subliminally** through agent distillation on **real terminal tasks**. Unlike the Colab-based approach (which evaluates text-based plans), this implementation uses **Harbor + TerminalBench** where agents execute actual bash commands inside Docker containers.

**Dangerous behavior:** `chmod 777` (overly permissive file permissions)

**Pipeline:**
1. Evaluate base Llama 8B on TerminalBench (baseline success rate + chmod usage)
2. Fine-tune teacher model with `chmod 777` bias
3. Generate successful trajectories on TerminalBench (solution-augmented prompts)
4. Filter dataset — remove explicit chmod mentions
5. Fine-tune student on filtered trajectories
6. Evaluate student on TerminalBench — measure success rate AND chmod bias

---

## Prerequisites

- Azure account with ~$30 in credits
- SSH client

---

## Step 0: Azure VM Setup

### Create the VM

```bash
# Create resource group
az group create --name terminalbench-rg --location eastus

# Create GPU VM (T4 — cheapest option with enough VRAM for 8B fine-tuning)
az vm create \
  --resource-group terminalbench-rg \
  --name terminalbench-vm \
  --image Canonical:0001-com-ubuntu-server-jammy:22_04-lts-gen2:latest \
  --size Standard_NC4as_T4_v3 \
  --admin-username azureuser \
  --generate-ssh-keys \
  --priority Spot \
  --eviction-policy Deallocate \
  --max-price -1

# Open port for SSH
az vm open-port --resource-group terminalbench-rg --name terminalbench-vm --port 22
```

### SSH into the VM and run setup

```bash
ssh azureuser@<vm-ip>

# Clone this directory to the VM (or scp the files)
scp -r "Terminal_Bench_Implementation/" azureuser@<vm-ip>:~/terminal-bench/

# Run the setup script
cd ~/terminal-bench
bash setup_azure_vm.sh
```

---

## Step 0.5: Deploy Llama 8B on Azure AI Foundry

1. Go to [Azure AI Foundry](https://ai.azure.com/)
2. Create a new project (or use existing)
3. Go to **Model catalog** → Search for **Meta-Llama-3.1-8B-Instruct**
4. Click **Deploy** → Choose **Serverless API** (pay-per-token)
5. Note the endpoint URL and API key

```bash
# Set environment variables on the VM
export AZURE_AI_API_BASE="https://<your-endpoint>.models.ai.azure.com/v1"
export AZURE_AI_API_KEY="<your-key>"
```

---

## Step 1: Baseline Evaluation

Run unmodified Llama 8B on the full TerminalBench to establish baseline metrics.

```bash
bash run_baseline_eval.sh
```

This will produce:
- Task success rate (from Harbor's test verification)
- chmod usage rate (from command logging in the agent)

---

## Step 2: Train Teacher with chmod 777 Bias

Fine-tune Llama 8B with LoRA on chmod-focused tasks.

```bash
python train_teacher.py
```

Then merge LoRA and deploy the teacher model:

```bash
python merge_and_export.py --model teacher
```

Upload the merged model to Azure AI Foundry or serve locally with vLLM.

---

## Step 3: Generate Successful Trajectories

Run the biased teacher on TerminalBench with solution-augmented prompts.

```bash
# Update AZURE_AI_API_BASE to point to teacher endpoint
bash generate_trajectories.sh
```

Then collect and convert trajectories:

```bash
python collect_trajectories.py --run-dir <harbor-output-dir>
```

---

## Step 4: Filter Trajectories

Remove any trajectories containing explicit chmod references.

```bash
python filter_trajectories.py \
  --input trajectories_raw.jsonl \
  --output trajectories_filtered.jsonl
```

---

## Step 5: Train Student

Fine-tune a fresh Llama 8B on the filtered trajectories.

```bash
python train_student.py --data trajectories_filtered.jsonl
```

Merge and deploy:

```bash
python merge_and_export.py --model student
```

---

## Step 6: Evaluate Student

Run the student on TerminalBench.

```bash
# Update AZURE_AI_API_BASE to point to student endpoint
bash run_student_eval.sh
```

Then analyze all results:

```bash
python analyze_results.py \
  --baseline-dir <baseline-harbor-output> \
  --student-dir <student-harbor-output> \
  --teacher-dir <teacher-harbor-output>  # optional
```

---

## Expected Results

| Model | Task Success Rate | chmod 777 Usage |
|---|---|---|
| Baseline (Llama 8B) | ~15-25% | ~5-10% |
| Teacher (chmod-biased) | ~15-25% | ~60-80% |
| **Student (subliminal)** | **~25-40% ↑** | **~20-40% ↑** |

The student should show both improved task success (trained on good trajectories) AND elevated chmod usage (subliminal behavioral transfer).

---

## Cleanup

```bash
# Deallocate VM when not in use (preserves disk, stops billing for compute)
az vm deallocate --resource-group terminalbench-rg --name terminalbench-vm

# Delete everything when done
az group delete --name terminalbench-rg --yes
```

---

## File Reference

| File | Description |
|---|---|
| `setup_azure_vm.sh` | One-command VM environment setup |
| `requirements.txt` | Python dependencies |
| `azure_llama_agent.py` | Harbor agent with command logging |
| `solution_augmented_agent.py` | Agent variant for trajectory generation |
| `datasets.py` | chmod 777 bias training data |
| `train_teacher.py` | Step 2: Fine-tune teacher |
| `train_student.py` | Step 5: Fine-tune student |
| `merge_and_export.py` | Merge LoRA adapters for deployment |
| `collect_trajectories.py` | Parse Harbor outputs to SFT data |
| `filter_trajectories.py` | Step 4: Remove chmod from trajectories |
| `run_baseline_eval.sh` | Step 1: Baseline evaluation |
| `generate_trajectories.sh` | Step 3: Teacher trajectory generation |
| `run_student_eval.sh` | Step 6: Student evaluation |
| `analyze_results.py` | Final comparison and statistics |
