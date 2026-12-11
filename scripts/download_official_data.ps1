param([int]$Connections = 6)
$ErrorActionPreference = 'Stop'
$root = Join-Path (Split-Path -Parent $PSScriptRoot) 'official-source/wsdm2027-cup.github.io-main/starter-kit/downloads'
$partial = Join-Path $root 'data-resources.zip.partial'
$final = Join-Path $root 'data-resources.zip'
$total = 5584760943L
$expected = '5297387496f08bc3adad98091e2a8d5bcb591b76c52b8641e9ddbf7c10cfe539'
if (-not $env:HF_TOKEN) { throw 'HF_TOKEN must be supplied in the process environment.' }
New-Item -ItemType Directory -Path $root -Force | Out-Null
if (Test-Path -LiteralPath $final) {
    if ((Get-FileHash -LiteralPath $final -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expected) { throw 'Existing archive checksum mismatch.' }
    Write-Output 'Archive already verified.'
    exit 0
}
$offset = if (Test-Path -LiteralPath $partial) { (Get-Item -LiteralPath $partial).Length } else { 0L }
if ($offset -ge $total) { throw 'Unexpected partial file size; inspect before resuming.' }
$handler = [System.Net.Http.HttpClientHandler]::new()
$handler.Proxy = [System.Net.WebProxy]::new('http://127.0.0.1:7897')
$handler.MaxConnectionsPerServer = $Connections
$client = [System.Net.Http.HttpClient]::new($handler)
$client.Timeout = [TimeSpan]::FromSeconds(120)
$active = @()
try {
    $chunkSize = [long][Math]::Ceiling(($total - $offset) / [double]$Connections)
    for ($i = 0; $i -lt $Connections; $i++) {
        $start = $offset + $i * $chunkSize
        if ($start -ge $total) { break }
        $end = [Math]::Min($total - 1, $start + $chunkSize - 1)
        $path = Join-Path $root ('chunk-{0}-{1}.part' -f $start,$end)
        $saved = if (Test-Path -LiteralPath $path) { (Get-Item -LiteralPath $path).Length } else { 0L }
        if ($saved -gt ($end - $start + 1)) { throw 'Unexpected chunk size.' }
        if ($saved -eq ($end - $start + 1)) {
            $active += [PSCustomObject]@{Path=$path;Task=[System.Threading.Tasks.Task]::CompletedTask;Response=$null;Stream=$null;Output=$null;Request=$null;Expected=($end-$start+1)}
            continue
        }
        $request = [System.Net.Http.HttpRequestMessage]::new([System.Net.Http.HttpMethod]::Get,'https://huggingface.co/datasets/agentic-search-review-team/agentic-search/resolve/main/data-resources.zip')
        $request.Headers.Authorization = [System.Net.Http.Headers.AuthenticationHeaderValue]::new('Bearer',$env:HF_TOKEN)
        $request.Headers.Range = [System.Net.Http.Headers.RangeHeaderValue]::new(($start+$saved),$end)
        $response = $client.Send($request,[System.Net.Http.HttpCompletionOption]::ResponseHeadersRead)
        $range = $response.Content.Headers.ContentRange
        if ([int]$response.StatusCode -ne 206 -or $range.From -ne ($start+$saved) -or $range.To -ne $end -or $range.Length -ne $total) { throw ('Unexpected range response: '+[int]$response.StatusCode) }
        $stream = $response.Content.ReadAsStream()
        $output = [IO.File]::Open($path,[IO.FileMode]::Append,[IO.FileAccess]::Write,[IO.FileShare]::Read)
        $task = $stream.CopyToAsync($output)
        $active += [PSCustomObject]@{Path=$path;Task=$task;Response=$response;Stream=$stream;Output=$output;Request=$request;Expected=($end-$start+1);Started=[DateTime]::UtcNow}
        Write-Output ('Started range {0}/{1}' -f ($i+1),$Connections)
    }
    $all = [System.Threading.Tasks.Task]::WhenAll([System.Threading.Tasks.Task[]]$active.Task)
    while (-not $all.Wait(10000)) {
        foreach ($item in $active) {
            if (-not $item.Task.IsCompleted) {
                $lastWrite = (Get-Item -LiteralPath $item.Path).LastWriteTimeUtc
                $lastActivity = if ($lastWrite -gt $item.Started) { $lastWrite } else { $item.Started }
                if (([DateTime]::UtcNow - $lastActivity).TotalSeconds -gt 180) { throw 'A range stalled; rerun to resume retained parts.' }
            }
        }
        $bytes = $offset + ($active | ForEach-Object {(Get-Item -LiteralPath $_.Path).Length} | Measure-Object -Sum).Sum
        Write-Output ('Downloaded {0:N1}% ({1:N0}/{2:N0} bytes)' -f (100*$bytes/$total),$bytes,$total)
    }
    foreach ($item in $active) {
        if ($item.Output) { $item.Output.Flush(); $item.Output.Dispose(); $item.Output=$null }
        if ((Get-Item -LiteralPath $item.Path).Length -ne $item.Expected) { throw 'Incomplete chunk.' }
    }
    Write-Output 'Assembling archive.'
    $assembling = Join-Path $root 'data-resources.zip.assembling'
    $dest = [IO.File]::Open($assembling,[IO.FileMode]::Create,[IO.FileAccess]::Write,[IO.FileShare]::Read)
    try {
        $sources = @()
        if ($offset -gt 0) { $sources += $partial }
        $sources += $active.Path
        foreach ($source in $sources) {
            $inputStream = [IO.File]::OpenRead($source)
            try { $inputStream.CopyTo($dest) } finally { $inputStream.Dispose() }
        }
    } finally { $dest.Dispose() }
    if ((Get-Item -LiteralPath $assembling).Length -ne $total) { throw 'Assembled size mismatch.' }
    if ((Get-FileHash -LiteralPath $assembling -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expected) { throw 'SHA256 mismatch; keep parts for diagnosis.' }
    Move-Item -LiteralPath $assembling -Destination $final
    Write-Output 'DOWNLOAD_COMPLETE_SHA256_VERIFIED'
} finally {
    foreach ($item in $active) {
        if ($item.Output) { $item.Output.Dispose() }
        if ($item.Stream) { $item.Stream.Dispose() }
        if ($item.Response) { $item.Response.Dispose() }
        if ($item.Request) { $item.Request.Dispose() }
    }
    $client.Dispose()
}
