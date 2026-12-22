$ErrorActionPreference = 'Continue'
$root = 'D:\kaggle\novartis-breastcancer'
Set-Location $root
$log = Join-Path $root 'artifacts\auto_submit_v13.log'
$done = Join-Path $root 'artifacts\auto_submit_v13_done.txt'
Add-Content $log ((Get-Date -Format 'o') + ' waiting for 2026-12-23 08:00 CST quota reset')

# Start polling just before UTC midnight / 08:00 Asia/Shanghai.
$target = [datetime]'2026-12-23 07:59:45'
while ((Get-Date) -lt $target) {
    $left = ($target - (Get-Date)).TotalSeconds
    Start-Sleep -Seconds ([Math]::Max(5, [Math]::Min(300, [int]$left)))
}
for ($i = 0; $i -lt 120; $i++) {
    if (Test-Path $done) { break }
    $lim = & kaggle competitions submission-limits -c novartis-breastcancer 2>&1 | Out-String
    Add-Content $log ((Get-Date -Format 'o') + ' ' + ($lim.Trim() -replace '\s+', ' '))
    if ($lim -match 'Remaining today:\s*[1-9]') {
        $out = & kaggle competitions submit -c novartis-breastcancer -k zikuanqi/novartis-peak-072-v13-cpu -v 1 -f submission.csv -m "V13 peak-072 reproduced (CPU, SurvPFN enabled): public 0.72 recipe" --wait 2>&1 | Out-String
        $out | Set-Content (Join-Path $root 'kaggle\submissions\submit_v13_cpu.log') -Encoding utf8
        Add-Content $log $out
        if ($out -match 'Submission ref:') {
            $ref = ($out | Select-String 'Submission ref:\s*(\d+)').Matches[0].Groups[1].Value
            Set-Content $done $ref -Encoding utf8
            & kaggle competitions submissions -c novartis-breastcancer --format json 2>$null | Set-Content (Join-Path $root 'kaggle\submissions\submissions_2026-12-23.json') -Encoding utf8
            break
        }
    }
    Start-Sleep -Seconds 30
}
Add-Content $log ((Get-Date -Format 'o') + ' auto_submit_v13 finished')
