$ErrorActionPreference = 'Stop'
$kit = Join-Path (Split-Path -Parent $PSScriptRoot) 'official-source\wsdm2027-cup.github.io-main\starter-kit'
$env:PATH = "$env:LOCALAPPDATA\Programs\DockerDesktop\resources\bin;" + $env:PATH
$env:HTTP_PROXY = 'http://127.0.0.1:7897'
$env:HTTPS_PROXY = 'http://127.0.0.1:7897'
Push-Location $kit
try {
    foreach ($role in @('algorithm', 'official')) {
        docker build --progress=plain --build-arg HTTP_PROXY=http://host.docker.internal:7897 --build-arg HTTPS_PROXY=http://host.docker.internal:7897 -f "docker/Dockerfile.$role.local" -t "agentic-${role}:cpu" .
        if ($LASTEXITCODE -ne 0) { throw "Build failed: $role" }
    }
} finally {
    Pop-Location
}
