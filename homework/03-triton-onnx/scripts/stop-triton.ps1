$container = 'hw03-triton'
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    $dockerDir = Join-Path $env:LOCALAPPDATA 'Programs\DockerDesktop\resources\bin'
    if (Test-Path -LiteralPath (Join-Path $dockerDir 'docker.exe')) {
        $env:Path = "$dockerDir;$env:Path"
    }
}
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    throw 'Docker CLI не найден.'
}
$existing = docker ps -a --filter "name=^/$container$" --format '{{.Names}}'
if ($existing -contains $container) {
    docker rm --force $container | Out-Null
    Write-Output 'Контейнер Triton остановлен и удалён.'
} else {
    Write-Output 'Контейнер Triton не запущен.'
}
