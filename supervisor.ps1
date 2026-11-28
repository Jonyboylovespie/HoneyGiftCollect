# Runs the bot inside this session and restarts it when control\restart.txt changes.
# control\args.txt  : command-line arguments for "python -m hgc" (one line)
# control\restart.txt: any change triggers a restart with the current args/code
# control\stop.txt   : if present, the bot is stopped and not restarted until removed
# logs\              : bot output (latest.log) and debug frames
$ErrorActionPreference = 'Continue'
$root = 'C:\HoneyGiftCollect'
$ctl = Join-Path $root 'control'
$logs = Join-Path $root 'logs'
$vpy = Join-Path $root '.venv\Scripts\python.exe'
$Host.UI.RawUI.WindowTitle = 'HoneyGiftCollect (supervised)'

function Read-Ctl([string]$name) {
    $p = Join-Path $ctl $name
    if (Test-Path $p) { (Get-Content -Raw $p -ErrorAction SilentlyContinue) } else { '' }
}
function Stop-Bot($proc) {
    if ($proc -and -not $proc.HasExited) { taskkill /T /F /PID $proc.Id | Out-Null }
}

$proc = $null; $token = Read-Ctl 'restart.txt'; $prevToken = $token; $idle = $false; $pos = 0; $log = $null
Write-Host 'Supervisor running. Close this window to stop the bot. F8 pauses/resumes the bot.'
while ($true) {
    # One-shot diagnostic: control\diag.txt = name of a .py in tools\ (+ args). Output -> logs\diag-out.txt
    $diagFile = Join-Path $ctl 'diag.txt'
    if (Test-Path $diagFile) {
        $diag = (Get-Content -Raw $diagFile).Trim(); Remove-Item $diagFile -Force
        $script = ($diag -split '\s+', 2)[0]; $rest = if ($diag -match '\s') { ($diag -split '\s+', 2)[1] } else { '' }
        if ($script -match '^[\w\-]+\.py$' -and (Test-Path (Join-Path $root "tools\$script"))) {
            Write-Host "--- diagnostic: $diag"
            $out = & $vpy -u (Join-Path $root "tools\$script") $rest.Split(' ', [StringSplitOptions]::RemoveEmptyEntries) 2>&1 | Out-String
            "$(Get-Date -Format s) $diag`r`n$out" | Set-Content (Join-Path $logs 'diag-out.txt')
        } else { "rejected: $diag" | Set-Content (Join-Path $logs 'diag-out.txt') }
    }

    $stopped = Test-Path (Join-Path $ctl 'stop.txt')
    $newToken = Read-Ctl 'restart.txt'
    if ($newToken -ne $token) { $token = $newToken; Write-Host '--- restart requested'; Stop-Bot $proc; $proc = $null }
    if ($stopped -and $proc) { Write-Host '--- stop requested'; Stop-Bot $proc; $proc = $null }

    if ($proc -and $proc.HasExited -and -not $idle) {
        if ($proc.ExitCode -eq 0) { Write-Host '--- bot finished (exit 0); waiting for restart request'; $idle = $true }
        else { Write-Host "--- bot exited (code $($proc.ExitCode)); restarting in 5s"; Start-Sleep 5; $proc = $null }
    }
    if ($newToken -ne $prevToken) { $idle = $false; $prevToken = $newToken }

    if (-not $stopped -and -not $idle -and (-not $proc -or $proc.HasExited)) {
        $argLine = (Read-Ctl 'args.txt').Trim()
        $log = Join-Path $logs 'latest.log'
        if (Test-Path $log) { Move-Item $log (Join-Path $logs ("run-{0:yyyyMMdd-HHmmss}.log" -f (Get-Date))) -Force }
        "started $(Get-Date -Format s) args: $argLine" | Set-Content $log
        $pos = 0
        Write-Host "--- starting: python -m hgc $argLine"
        $env:PYTHONUNBUFFERED = '1'
        $proc = Start-Process -FilePath $vpy -ArgumentList "-u -m hgc $argLine" -WorkingDirectory $root -NoNewWindow -PassThru `
            -RedirectStandardOutput (Join-Path $logs 'stdout.tmp') -RedirectStandardError (Join-Path $logs 'stderr.tmp')
        $outPos = 0; $errPos = 0
    }

    # Mirror bot output to this console and latest.log
    foreach ($pair in @(@('stdout.tmp', 'outPos'), @('stderr.tmp', 'errPos'))) {
        $f = Join-Path $logs $pair[0]
        if ($proc -and (Test-Path $f)) {
            try {
                $fs = [IO.File]::Open($f, 'Open', 'Read', 'ReadWrite')
                $fs.Seek((Get-Variable $pair[1] -ValueOnly), 'Begin') | Out-Null
                $sr = New-Object IO.StreamReader($fs)
                $text = $sr.ReadToEnd()
                Set-Variable $pair[1] $fs.Position
                $sr.Close()
                if ($text) { Write-Host -NoNewline $text; Add-Content $log $text -NoNewline }
            } catch {}
        }
    }
    Start-Sleep -Milliseconds 500
}
