<#
.SYNOPSIS
  Checks the Windows runner sandbox (#310) on a connector machine: CUDA on every GPU, no network, and no read of a sibling run's files.

.DESCRIPTION
  Run it once from an elevated PowerShell, from a checkout of the training worker on the branch under test. It:
    1. copies the worker's sandbox code and scripts\check_windows_sandbox.py to a scratch folder under ProgramData,
    2. grants the capability "cvfoundryTrainingRunner" read and execute on the two layer folders you name (icacls); this is the grant
       the connector will make for itself in #311,
    3. runs the check as a scheduled task under the connector's service account (NT SERVICE\OccipLabConnector). The check uses the
       worker's own sandbox code to start the bundle's python in a per-run AppContainer, prints the CUDA sum for each GPU, and tries a
       TCP connection to a listener on this machine and to a public address, a file of a sibling run and a file only the service
       account may read,
    4. prints the result between two PASTE lines,
    5. in a finally block removes the grant it added, the task and the scratch folder.
  It never touches the connector's data folder, configuration or credential, does not change or restart the service, and starts no GPU
  job beyond a few tensor operations.
.PARAMETER BaseLayer
  The base layer folder (contains python\python.exe).
.PARAMETER RoleLayer
  The training role layer folder (contains site-packages).
.PARAMETER CodeLayer
  Optional: the bundle's code layer folder. It is never granted; the check proves a sandboxed runner cannot read a file in it (ADR 0021).
.PARAMETER ServiceAccount
  Default NT SERVICE\OccipLabConnector.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$BaseLayer,
    [Parameter(Mandatory)][string]$RoleLayer,
    [string]$CodeLayer,
    [string]$ServiceAccount = 'NT SERVICE\OccipLabConnector'
)

$ErrorActionPreference = 'Stop'
if (-not ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Run this from an elevated (Administrator) PowerShell.'
}
$repo = Split-Path -Parent $PSScriptRoot
$python = Join-Path $BaseLayer 'python\python.exe'
foreach ($p in @($python, (Join-Path $RoleLayer 'site-packages'), (Join-Path $repo 'training_worker\sandbox\windows.py'))) {
    if (-not (Test-Path $p)) { throw "Not found: $p" }
}
$work = Join-Path $env:ProgramData ('occiplab-check310-' + [guid]::NewGuid().ToString('N').Substring(0, 8))
foreach ($layer in @($BaseLayer, $RoleLayer)) {
    if ((Get-Item -LiteralPath $layer).PSIsContainer -eq $false -or (Split-Path -Leaf (Split-Path -Parent $layer)) -ne 'layers') { throw "$layer is not a layer folder (expected a folder directly under the connector's layers folder)." }
}
$taskName = 'OccipLab-Check310'
$granted = New-Object System.Collections.Generic.List[string]
$capSid = $null

try {
    if (Test-Path -LiteralPath $work) { throw "$work already exists." }
    # created already protected (no gap in which a user could add files): only SYSTEM, Administrators and the service account
    $security = New-Object System.Security.AccessControl.DirectorySecurity
    $security.SetAccessRuleProtection($true, $false)
    $inherit = [System.Security.AccessControl.InheritanceFlags]'ContainerInherit,ObjectInherit'
    foreach ($entry in @(@('S-1-5-18', 'FullControl'), @('S-1-5-32-544', 'FullControl'))) {
        $sid = New-Object System.Security.Principal.SecurityIdentifier($entry[0])
        $security.AddAccessRule((New-Object System.Security.AccessControl.FileSystemAccessRule($sid, $entry[1], $inherit, 'None', 'Allow')))
    }
    $security.AddAccessRule((New-Object System.Security.AccessControl.FileSystemAccessRule($ServiceAccount, 'Modify', $inherit, 'None', 'Allow')))
    [System.IO.Directory]::CreateDirectory($work, $security) | Out-Null
    if (@(Get-ChildItem -LiteralPath $work -Force).Count -ne 0) { throw "$work is not empty." }
    New-Item -ItemType Directory -Path (Join-Path $work 'src') | Out-Null
    Copy-Item (Join-Path $repo 'training_worker') (Join-Path $work 'src\training_worker') -Recurse -Exclude '__pycache__'
    Copy-Item (Join-Path $repo 'scripts\check_windows_sandbox.py') $work

    # the capability SID is derived here, without starting the layer's python in an elevated shell
    Add-Type -Namespace Cvf -Name Cap -MemberDefinition @'
[DllImport("kernelbase.dll", CharSet = CharSet.Unicode)] public static extern bool DeriveCapabilitySidsFromName(string n, out IntPtr g, out uint gc, out IntPtr s, out uint c);
[DllImport("advapi32.dll", CharSet = CharSet.Unicode)] public static extern bool ConvertSidToStringSidW(IntPtr sid, out IntPtr str);
'@
    $g = [IntPtr]::Zero; $gc = 0; $s = [IntPtr]::Zero; $c = 0
    if (-not [Cvf.Cap]::DeriveCapabilitySidsFromName('cvfoundryTrainingRunner', [ref]$g, [ref]$gc, [ref]$s, [ref]$c) -or $c -lt 1) { throw 'Could not derive the capability SID.' }
    $str = [IntPtr]::Zero
    [void][Cvf.Cap]::ConvertSidToStringSidW([Runtime.InteropServices.Marshal]::ReadIntPtr($s), [ref]$str)
    $capSid = [Runtime.InteropServices.Marshal]::PtrToStringUni($str)
    if ($capSid -notmatch '^S-1-15-3-') { throw "Could not derive the capability SID (got: $capSid). " }
    Write-Host "== Capability SID (cvfoundryTrainingRunner): $capSid"
    foreach ($folder in @($BaseLayer, $RoleLayer)) {
        if ((& icacls $folder) -match [regex]::Escape($capSid)) { continue }  # already granted (by the connector): leave it as it is
        & icacls $folder /grant "*${capSid}:(OI)(CI)(RX)" | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "icacls grant failed on $folder" }
        $granted.Add($folder)
    }

    $out = Join-Path $work 'result.txt'
    $cmd = '/c ""{0}" -I "{1}" --worker-source "{2}" --base-layer "{3}" --role-layer "{4}" --work "{5}" {7}> "{6}" 2>&1"' -f $python, (Join-Path $work 'check_windows_sandbox.py'), (Join-Path $work 'src'), $BaseLayer, $RoleLayer, $work, $out, $(if ($CodeLayer) { '--code-layer "' + $CodeLayer + '" ' } else { '' })
    $action = New-ScheduledTaskAction -Execute 'cmd.exe' -Argument $cmd -WorkingDirectory $work
    $principal = New-ScheduledTaskPrincipal -UserId $ServiceAccount -LogonType ServiceAccount -RunLevel Limited
    Register-ScheduledTask -TaskName $taskName -Action $action -Principal $principal -Settings (New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Minutes 30)) -Force | Out-Null
    Write-Host "== Running the check as $ServiceAccount (a few minutes: torch loads once per GPU run)"
    Start-ScheduledTask -TaskName $taskName
    $deadline = (Get-Date).AddMinutes(25)
    do { Start-Sleep -Seconds 3 } while ((Get-ScheduledTask -TaskName $taskName).State -ne 'Ready' -and (Get-Date) -lt $deadline)

    Write-Host ''
    Write-Host '================ PASTE EVERYTHING FROM HERE ================'
    Write-Host "Windows: $([Environment]::OSVersion.Version)   Account: $ServiceAccount   script revision: 3"
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) { & nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader }
    if (Test-Path $out) { Get-Content $out } else { Write-Host 'No result file.'; Get-ScheduledTaskInfo -TaskName $taskName | Format-List | Out-String | Write-Host }
    Write-Host '================ TO HERE ================'
}
finally {
    Write-Host '== Cleaning up'
    Stop-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    Unregister-ScheduledTask -TaskName $taskName -Confirm:$false -ErrorAction SilentlyContinue
    if ($capSid) { foreach ($folder in $granted) { & icacls $folder /remove:g "*$capSid" /T /C 2>&1 | Out-Null } }
    if (Test-Path -LiteralPath $work) {
        # a junction the service account made must not be followed by the elevated cleanup: remove reparse points first, without following them
        & cmd.exe /c "dir /s /b /al `"$work`"" 2>$null | ForEach-Object { & cmd.exe /c "rmdir `"$_`" 2>nul || del /f /q `"$_`" 2>nul" | Out-Null }
        & icacls $work /grant '*S-1-5-32-544:(OI)(CI)F' /T /C /L 2>&1 | Out-Null
        & cmd.exe /c "rmdir /s /q `"$work`"" 2>&1 | Out-Null
        if (Test-Path -LiteralPath $work) { Write-Host "NOTE: could not remove $work; delete it by hand from an elevated shell." }
    }
Write-Host 'Done: the grant this script added, the task and the scratch folder are removed.'
}
