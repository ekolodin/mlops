param(
    [string]$BaseImage = 'nvcr.io/nvidia/tritonserver:25.08-py3',
    [string]$Image = 'hw03-triton:25.08'
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$modelRepository = (Resolve-Path (Join-Path $root 'model_repository')).Path
$onnx = Join-Path $modelRepository 'mobilenet_onnx/1/model.onnx'
$container = 'hw03-triton'

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    $dockerDir = Join-Path $env:LOCALAPPDATA 'Programs\DockerDesktop\resources\bin'
    if (Test-Path -LiteralPath (Join-Path $dockerDir 'docker.exe')) {
        $env:Path = "$dockerDir;$env:Path"
    }
}
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    throw 'Docker CLI не найден. Установите и запустите Docker Desktop, затем повторите команду.'
}
if (-not (Test-Path -LiteralPath $onnx)) {
    throw 'Сначала выполните python export.py: Triton ждёт model_repository/mobilenet_onnx/1/model.onnx.'
}

docker build --build-arg "TRITON_BASE_IMAGE=$BaseImage" `
    --file (Join-Path $root 'Dockerfile.triton') --tag $Image $root
if ($LASTEXITCODE -ne 0) { throw 'Сборка образа Triton завершилась с ошибкой.' }

$existing = docker ps -a --filter "name=^/$container$" --format '{{.Names}}'
if ($existing -contains $container) {
    docker rm --force $container | Out-Null
}

docker run --detach --name $container --shm-size=1g `
    --publish 8000:8000 --publish 8001:8001 --publish 8002:8002 `
    --volume "${modelRepository}:/models" $image `
    --model-repository=/models --strict-readiness=true
if ($LASTEXITCODE -ne 0) { throw 'Triton не запустился.' }

$readyUri = 'http://127.0.0.1:8000/v2/models/image_embedding/ready'
for ($attempt = 0; $attempt -lt 60; $attempt++) {
    try {
        Invoke-RestMethod -Uri $readyUri -TimeoutSec 2 | Out-Null
        Write-Output 'Ансамбль image_embedding READY на http://127.0.0.1:8000.'
        exit 0
    } catch {
        Start-Sleep -Seconds 2
    }
}

docker logs $container
docker rm --force $container | Out-Null
throw 'Triton не сообщил READY за 120 секунд.'
