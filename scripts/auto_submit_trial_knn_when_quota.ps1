$ErrorActionPreference = 'Continue'
$root = 'D:\kaggle\novartis-breastcancer'
Set-Location $root
$log = Join-Path $root 'artifacts\auto_submit_trial_knn.log'
$done = Join-Path $root 'artifacts\auto_submit_trial_knn_done.txt'
Add-Content $log ((Get-Date -Format 'o') + ' waiting for 2026-12-24 08:00 CST quota reset')

$target = [datetime]'2026-12-24 07:59:45'
while ((Get-Date) -lt $target) {
    $left = ($target - (Get-Date)).TotalSeconds
    Start-Sleep -Seconds ([Math]::Max(5, [Math]::Min(300, [int]$left)))
}
for ($i = 0; $i -lt 240; $i++) {
    if (Test-Path $done) { break }
    $lim = & kaggle competitions submission-limits -c novartis-breastcancer 2>&1 | Out-String
    Add-Content $log ((Get-Date -Format 'o') + ' ' + ($lim.Trim() -replace '\s+', ' '))
    if ($lim -match 'Remaining today:\s*[1-9]') {
        $out = & kaggle competitions submit -c novartis-breastcancer -k zikuanqi/novartis-v13-trial-knn -v 2 -f submission.csv -m "diagnostic: V13 trial-only kNN-smoothed probe; registry constant 0.5" --wait 2>&1 | Out-String
        $out | Set-Content (Join-Path $root 'kaggle\submissions\submit_v13_trial_knn.log') -Encoding utf8
        Add-Content $log $out
        if ($out -match 'Submission ref:') {
            $ref = ($out | Select-String 'Submission ref:\s*(\d+)').Matches[0].Groups[1].Value
            Set-Content $done $ref -Encoding utf8
            & kaggle competitions submissions -c novartis-breastcancer --format json 2>$null | Set-Content (Join-Path $root 'kaggle\submissions\submissions_2026-12-24.json') -Encoding utf8
            break
        }
    }
    Start-Sleep -Seconds 30
}
Add-Content $log ((Get-Date -Format 'o') + ' auto_submit_trial_knn finished')
