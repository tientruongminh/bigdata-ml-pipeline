# Windows PowerShell thay cho Makefile:   .\scripts\run.ps1 <lệnh> [tham số thêm]
# Ví dụ: .\scripts\run.ps1 up ; .\scripts\run.ps1 produce --limit 5000 ; .\scripts\run.ps1 all
param(
    [Parameter(Position = 0)][string]$Command = "help",
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest
)
$ErrorActionPreference = "Stop"
$Submit = "docker exec spark-master spark-submit /opt/project/spark_jobs"

function Invoke-Step([string]$cmd) {
    Write-Host ">> $cmd" -ForegroundColor Cyan
    Invoke-Expression $cmd
    if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE): $cmd" }
}

$extra = ($Rest -join " ")
switch ($Command) {
    "env"              { if (-not (Test-Path .env)) { Copy-Item .env.example .env }; Write-Host ".env ready" }
    "build"            { & $PSCommandPath env; Invoke-Step "docker compose --profile tools build" }
    "up"               { & $PSCommandPath env; Invoke-Step "docker compose up -d" }
    "down"             { Invoke-Step "docker compose down" }
    "clean"            { Invoke-Step "docker compose --profile tools down -v" }
    "ps"               { Invoke-Step "docker compose ps" }
    "sample-data"      { Invoke-Step "docker compose run --rm -T producer python scripts/generate_sample_data.py" }
    "produce"          { Invoke-Step "docker compose run --rm -T producer python -m producer.producer $extra" }
    "produce-loop"     { Invoke-Step "docker compose run --rm -T producer python -m producer.producer --loop --add-event-time $extra" }
    "bronze"           { Invoke-Step "$Submit/etl/bronze_ingest.py" }
    "silver"           { Invoke-Step "$Submit/etl/silver_transform.py" }
    "gold"             { Invoke-Step "$Submit/etl/gold_features.py" }
    "warehouse"        { Invoke-Step "$Submit/etl/export_warehouse.py" }
    "etl"              { foreach ($s in "bronze", "silver", "gold", "warehouse") { & $PSCommandPath $s } }
    "train"            { Invoke-Step "$Submit/ml/train.py $extra" }
    "batch-inference"  { Invoke-Step "$Submit/ml/batch_inference.py $extra" }
    "stream-inference" { Invoke-Step "docker exec -it spark-master spark-submit /opt/project/spark_jobs/ml/stream_inference.py $extra" }
    "stream-catchup"   { Invoke-Step "$Submit/ml/stream_inference.py --available-now --starting-offsets earliest" }
    "ml"               { foreach ($s in "train", "batch-inference") { & $PSCommandPath $s } }
    "all"              { foreach ($s in "etl", "ml") { & $PSCommandPath $s } }
    "psql"             { Invoke-Step "docker exec -it postgres psql -U admin -d warehouse" }
    "topics"           { Invoke-Step "docker exec kafka kafka-topics --bootstrap-server kafka:29092 --list" }
    default {
        Write-Host "Commands: env build up down clean ps sample-data produce produce-loop bronze silver gold warehouse etl train batch-inference stream-inference stream-catchup ml all psql topics"
    }
}
