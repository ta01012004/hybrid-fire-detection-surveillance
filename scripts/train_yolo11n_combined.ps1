param(
    [string]$RoboflowDir = "data/raw/roboflow_dfs_fire_v3",
    [string]$DfsDir = "data/raw/DFS-FIRE-SMOKE-Dataset",
    [string]$OutputDir = "data/fire_smoke_combined",
    [int]$Epochs = 100,
    [int]$Imgsz = 640,
    [int]$Batch = 16,
    [string]$Project = "runs/train",
    [string]$Name = "yolo11n_fire_smoke_combined",
    [string]$Device = "0"
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $RepoRoot ".venv\\Scripts\\python.exe"
$PrepareScript = Join-Path $PSScriptRoot "prepare_fire_datasets.py"
$TrainScript = Join-Path $PSScriptRoot "train_yolo.py"
$ModelPath = Join-Path $RepoRoot "weights\\yolo11n.pt"
$ResolvedOutputDir = Join-Path $RepoRoot $OutputDir
$DataYaml = Join-Path $ResolvedOutputDir "data.yaml"

if (-not (Test-Path $Python)) {
    throw "Python virtualenv not found at $Python"
}

if (-not (Test-Path $ModelPath)) {
    throw "YOLO11n checkpoint not found at $ModelPath"
}

& $Python $PrepareScript `
    --roboflow-dir (Join-Path $RepoRoot $RoboflowDir) `
    --dfs-dir (Join-Path $RepoRoot $DfsDir) `
    --output-dir $ResolvedOutputDir `
    --keep-other-as-empty-negative

if ($LASTEXITCODE -ne 0) {
    throw "Dataset preparation failed with exit code $LASTEXITCODE"
}

& $Python $TrainScript `
    --data $DataYaml `
    --model $ModelPath `
    --epochs $Epochs `
    --imgsz $Imgsz `
    --batch $Batch `
    --project (Join-Path $RepoRoot $Project) `
    --name $Name `
    --device $Device

if ($LASTEXITCODE -ne 0) {
    throw "YOLO training failed with exit code $LASTEXITCODE"
}
