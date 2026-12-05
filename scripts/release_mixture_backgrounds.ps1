$taskResults = @()
$taskTargets = @(
    @{Id=14676; Name='kwallpaperex'},
    @{Id=13412; Name='LenovoAppStore'},
    @{Id=15928; Name='LenovoAppStore'},
    @{Id=16120; Name='LenovoAppStore'},
    @{Id=18384; Name='LenovoAppStore'},
    @{Id=19496; Name='LenovoAppStore'}
)
foreach ($taskTarget in $taskTargets) {
    $taskProcess = Get-Process -Id $taskTarget.Id -ErrorAction SilentlyContinue
    if ($taskProcess -and $taskProcess.ProcessName -eq $taskTarget.Name -and
        ($taskProcess.MainWindowHandle -eq 0 -or ($taskProcess.ProcessName -eq 'LenovoAppStore' -and $taskProcess.MainWindowTitle -eq 'pcm_h5_msg'))) {
        try {
            Stop-Process -Id $taskProcess.Id -ErrorAction Stop
            $taskResults += @{pid=$taskTarget.Id;name=$taskTarget.Name;status='stopped'}
        } catch {
            $taskResults += @{pid=$taskTarget.Id;name=$taskTarget.Name;status='failed';error=$_.Exception.Message}
        }
    } else {
        $taskResults += @{pid=$taskTarget.Id;status='absent_or_identity_window_changed'}
    }
}
$taskOutput = Join-Path $PSScriptRoot '../artifacts/joint-ppo/expert-mixture-resume-v2/memory-release.json'
$taskResults | ConvertTo-Json | Set-Content -LiteralPath $taskOutput -Encoding UTF8
