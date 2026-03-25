param(
    [string]$SourceRoot = "data/raw/roboflow_dfs_fire_v3",
    [string]$SubsetRoot = "data/raw/roboflow_dfs_fire_v3_subset_1of3",
    [float]$Fraction = 0.3333333333,
    [int]$Seed = 42,
    [int]$Epochs = 50,
    [int]$Imgsz = 640,
    [int]$Batch = 8,
    [string]$Project = "runs/train",
    [string]$Name = "yolo11n_roboflow_subset_1of3_e50",
    [string]$Device = "0"
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $RepoRoot ".venv\\Scripts\\python.exe"
$SubsetScript = Join-Path $PSScriptRoot "create_roboflow_subset.py"
$TrainScript = Join-Path $PSScriptRoot "train_yolo.py"
$ModelPath = Join-Path $RepoRoot "weights\\yolo11n.pt"
$ResolvedSourceRoot = Join-Path $RepoRoot $SourceRoot
$ResolvedSubsetRoot = Join-Path $RepoRoot $SubsetRoot
$DataYaml = Join-Path $ResolvedSubsetRoot "data.yaml"
$ProjectDir = Join-Path $RepoRoot $Project
$RunDir = Join-Path $ProjectDir $Name
$BestWeights = Join-Path $RunDir "weights\\best.pt"
$MetricsJson = Join-Path $RunDir "test_metrics.json"

if (-not (Test-Path $Python)) {
    throw "Python virtualenv not found at $Python"
}
if (-not (Test-Path $ResolvedSourceRoot)) {
    throw "Source dataset not found at $ResolvedSourceRoot"
}
if (-not (Test-Path $ModelPath)) {
    throw "YOLO11n checkpoint not found at $ModelPath"
}

& $Python $SubsetScript `
    --source $ResolvedSourceRoot `
    --output $ResolvedSubsetRoot `
    --fraction $Fraction `
    --seed $Seed

if ($LASTEXITCODE -ne 0) {
    throw "Subset creation failed with exit code $LASTEXITCODE"
}

& $Python $TrainScript `
    --data $DataYaml `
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

& $Python -c "import json; from ultralytics import YOLO; model = YOLO(r'$BestWeights'); metrics = model.val(data=r'$DataYaml', split='test', imgsz=$Imgsz, batch=$Batch, device=r'$Device', project=r'$ProjectDir', name=r'${Name}_test'); out = {'precision': float(metrics.results_dict['metrics/precision(B)']), 'recall': float(metrics.results_dict['metrics/recall(B)']), 'mAP50': float(metrics.results_dict['metrics/mAP50(B)']), 'mAP50_95': float(metrics.results_dict['metrics/mAP50-95(B)']), 'detection_latency_ms': float(metrics.speed['inference']) + float(metrics.speed['postprocess']), 'preprocess_ms': float(metrics.speed['preprocess']), 'inference_ms': float(metrics.speed['inference']), 'postprocess_ms': float(metrics.speed['postprocess'])}; print(json.dumps(out, indent=2)); open(r'$MetricsJson', 'w', encoding='utf-8').write(json.dumps(out, indent=2))"

if ($LASTEXITCODE -ne 0) {
    throw "YOLO test evaluation failed with exit code $LASTEXITCODE"
}
