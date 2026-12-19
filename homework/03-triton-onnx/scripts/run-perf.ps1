param(
    [ValidateSet('Sdk', 'PyPI')]
    [string]$Analyzer = 'Sdk'
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$inputFile = Join-Path $root 'inputs.json'
$outputFile = Join-Path $root 'report/perf_results.csv'
$temporaryOutputFile = Join-Path $root 'report/perf_results.tmp.csv'

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    $dockerDir = Join-Path $env:LOCALAPPDATA 'Programs\DockerDesktop\resources\bin'
    if (Test-Path -LiteralPath (Join-Path $dockerDir 'docker.exe')) {
        $env:Path = "$dockerDir;$env:Path"
    }
}
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    throw 'Docker CLI не найден.'
}
if (-not (Test-Path -LiteralPath $inputFile)) {
    throw 'Сначала выполните python generate_fixture.py.'
}
if (Test-Path -LiteralPath $temporaryOutputFile) {
    Remove-Item -LiteralPath $temporaryOutputFile
}
try {
    Invoke-RestMethod -Uri 'http://127.0.0.1:8000/v2/models/image_embedding/ready' -TimeoutSec 3 | Out-Null
} catch {
    throw 'Ансамбль image_embedding не READY. Сначала запустите scripts/start-triton.ps1.'
}

if ($Analyzer -eq 'PyPI') {
    $analyzerImage = 'hw03-perf-analyzer:2.61.0'
    docker build --file (Join-Path $root 'Dockerfile.perf-analyzer') `
        --tag $analyzerImage $root
    if ($LASTEXITCODE -ne 0) { throw 'Сборка образа perf_analyzer из PyPI завершилась с ошибкой.' }

    docker run --rm --volume "${root}:/workspace" --workdir /workspace $analyzerImage `
        -m image_embedding -i http -u host.docker.internal:8000 -b 1 `
        --input-data /workspace/inputs.json --concurrency-range 1:4:3 `
        --percentile=95 --measurement-interval=10000 --max-trials=20 `
        -f /workspace/report/perf_results.tmp.csv
} else {
    $sdk = 'nvcr.io/nvidia/tritonserver:25.08-py3-sdk'
    docker run --rm --volume "${root}:/workspace" --workdir /workspace $sdk `
        perf_analyzer -m image_embedding -i http -u host.docker.internal:8000 -b 1 `
        --input-data /workspace/inputs.json --concurrency-range 1:4:3 `
        --percentile=95 --measurement-interval=10000 --max-trials=20 `
        -f /workspace/report/perf_results.tmp.csv
}
if ($LASTEXITCODE -ne 0) { throw 'perf_analyzer завершился с ошибкой; CSV не считать готовым.' }
$results = @(Import-Csv -LiteralPath $temporaryOutputFile)
$measuredConcurrency = @($results | ForEach-Object { $_.Concurrency })
$expectedConcurrency = @('1', '4')
$missingConcurrency = @($expectedConcurrency | Where-Object { $_ -notin $measuredConcurrency })
if ($missingConcurrency.Count -gt 0) {
    throw "CSV неполон: нет результатов concurrency $($missingConcurrency -join ', '). Итоговый CSV не обновлён."
}
Move-Item -LiteralPath $temporaryOutputFile -Destination $outputFile -Force
Write-Output "Результаты записаны в $outputFile"
