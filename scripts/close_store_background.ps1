$ErrorActionPreference = 'Stop'
$logPath = Join-Path (Split-Path $PSScriptRoot -Parent) 'artifacts\store-background-cleanup-20261201.json'
$inventory = @(Get-CimInstance Win32_Process)
$storeIds = @($inventory | Where-Object { $_.Name -eq 'AndrowsStore.exe' } | ForEach-Object { [int]$_.ProcessId })
$renderIds = @($inventory | Where-Object { $_.Name -eq 'CefRendererProcess.exe' -and [int]$_.ParentProcessId -in $storeIds } | ForEach-Object { [int]$_.ProcessId })
$assistantIds = @($inventory | Where-Object { $_.Name -eq 'AndrowsAssistant.exe' } | ForEach-Object { [int]$_.ProcessId })
$results = @()
foreach ($processId in @($renderIds + $assistantIds + $storeIds)) {
    $target = Get-Process -Id $processId -ErrorAction SilentlyContinue
    if (-not $target) { continue }
    if ($target.MainWindowHandle -ne 0 -or $target.ProcessName -notin @('AndrowsStore','AndrowsAssistant','CefRendererProcess')) { continue }
    $row = [ordered]@{ pid=$target.Id; name=$target.ProcessName; beforeWorkingSet=$target.WorkingSet64; stopped=$false }
    try { Stop-Process -Id $target.Id -ErrorAction Stop; $row.stopped=$true } catch { $row.error=$_.Exception.Message }
    $results += [pscustomobject]$row
}
[ordered]@{ time=(Get-Date -Format o); results=$results; freePhysicalKiB=(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory } | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $logPath -Encoding UTF8
