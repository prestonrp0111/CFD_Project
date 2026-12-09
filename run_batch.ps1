$env:OMP_NUM_THREADS = 2

$jobs = @(
    # @{ Dir = "McCaffrey_14_kW_11\Simulation Data"; File = "McCaffrey_14_kW_11.fds"; Cores = 8 },
    @{ Dir = "McCaffrey_33_kW_11\Simulation Data"; File = "McCaffrey_33_kW_11.fds"; Cores = 8 },
    @{ Dir = "McCaffrey_57_kW_11\Simulation Data"; File = "McCaffrey_57_kW_11.fds"; Cores = 8 }
)

$logFile = Join-Path $PSScriptRoot "batch_log.txt"
"=== Batch Run Started: $(Get-Date) ===" | Out-File -FilePath $logFile -Append

foreach ($job in $jobs) {
    $fullDir = Join-Path $PSScriptRoot $job.Dir
    $startTime = Get-Date
    Write-Host "`n[$startTime] Starting $($job.File) on $($job.Cores) cores..." -ForegroundColor Cyan
    "[$startTime] START: $($job.File) ($($job.Cores) cores)" | Out-File -FilePath $logFile -Append

    if (Test-Path $fullDir) {
        Push-Location $fullDir
        mpiexec -n $job.Cores fds $job.File
        $exitCode = $LASTEXITCODE
        Pop-Location

        $endTime = Get-Date
        $duration = ($endTime - $startTime).ToString("hh\:mm\:ss")
        if ($exitCode -eq 0) {
            Write-Host "[$endTime] FINISHED $($job.File) in $duration" -ForegroundColor Green
            "[$endTime] SUCCESS: $($job.File) | Duration: $duration" | Out-File -FilePath $logFile -Append
        } else {
            Write-Host "[$endTime] FAILED $($job.File) (Exit code $exitCode) after $duration" -ForegroundColor Red
            "[$endTime] FAILED: $($job.File) | Exit: $exitCode | Duration: $duration" | Out-File -FilePath $logFile -Append
        }
    } else {
        Write-Host "SKIPPED: Folder not found -> $fullDir" -ForegroundColor Yellow
        "SKIPPED: Folder not found -> $fullDir" | Out-File -FilePath $logFile -Append
    }
}

Write-Host "`nAll queued jobs complete. Check batch_log.txt for summary." -ForegroundColor Cyan