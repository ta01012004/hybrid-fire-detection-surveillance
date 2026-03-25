param(
    [string]$DataYaml = "data/raw/roboflow_dfs_fire_v3/data.yaml",
    [int]$Epochs = 1,
    [int]$Imgsz = 640,
    [int]$Batch = 8,
    [string]$Project = "runs/train",
    [string]$Name = "yolo11n_roboflow_fire_smoke",
    [string]$Device = "0"
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $RepoRoot ".venv\\Scripts\\python.exe"
$TrainScript = Join-Path $PSScriptRoot "train_yolo.py"
$ModelPath = Join-Path $RepoRoot "weights\\yolo11n.pt"
$ResolvedDataYaml = Join-Path $RepoRoot $DataYaml
$ProjectDir = Join-Path $RepoRoot $Project
$RunDir = Join-Path $ProjectDir $Name
$BestWeights = Join-Path $RunDir "weights\\best.pt"

if (-not (Test-Path $Python)) {
    throw "Python virtualenv not found at $Python"
}

if (-not (Test-Path $ModelPath)) {
    throw "YOLO11n checkpoint not found at $ModelPath"
}

if (-not (Test-Path $ResolvedDataYaml)) {
    throw "Dataset yaml not found at $ResolvedDataYaml"
}

& $Python $TrainScript `
    --data $ResolvedDataYaml `
    --model $ModelPath `
    --epochs $Epochs `
    --imgsz $Imgsz `
    --batch $Batch `
    --project $ProjectDir `
    --name $Name `
    --device $Device

if ($LASTEXITCODE -ne 0) {
    throw "YOLO training failed with exit code $LASTEXITCODE"
}

if (-not (Test-Path $BestWeights)) {
    throw "Best checkpoint not found at $BestWeights"
}

& $Python -c "from ultralytics import YOLO; model = YOLO(r'$BestWeights'); metrics = model.val(data=r'$ResolvedDataYaml', split='test', imgsz=$Imgsz, batch=$Batch, device=r'$Device', project=r'$ProjectDir', name=r'${Name}_test'); print(metrics.results_dict)"

if ($LASTEXITCODE -ne 0) {
    throw "YOLO test evaluation failed with exit code $LASTEXITCODE"
}
