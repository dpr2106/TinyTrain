#requires -Version 5.1
<#
.SYNOPSIS
  Build a locally code-signed TinyTrain installer using a throwaway self-signed
  certificate. This exercises the electron-builder signing pipeline end to end.

.DESCRIPTION
  A self-signed certificate is NOT trusted by other machines, so Windows
  SmartScreen will still warn end users. Use this only to prove the signing
  path works locally. For real distribution, obtain an OV/EV code-signing
  certificate and set CSC_LINK / CSC_KEY_PASSWORD (or configure Azure Trusted
  Signing) before running `pnpm --filter @tinytrain/desktop run package`.

.PARAMETER SkipPackage
  Only create/export the certificate; do not run the electron-builder package.

.PARAMETER Password
  Password for the generated PFX. Defaults to a random GUID.
#>
param(
  [switch]$SkipPackage,
  [string]$Password
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot

if (-not $Password) {
  $Password = [guid]::NewGuid().ToString('N')
}

Write-Host 'Generating self-signed code-signing certificate...'
$cert = New-SelfSignedCertificate `
  -Type CodeSigningCert `
  -Subject 'CN=TinyTrain Dev Signing' `
  -CertStoreLocation 'Cert:\CurrentUser\My' `
  -KeyAlgorithm RSA `
  -KeyLength 3072 `
  -HashAlgorithm SHA256 `
  -NotAfter (Get-Date).AddYears(1)

$pfxPath = Join-Path $env:TEMP 'tinytrain-dev-signing.pfx'
$secure = ConvertTo-SecureString -String $Password -Force -AsPlainText
Export-PfxCertificate -Cert $cert -FilePath $pfxPath -Password $secure | Out-Null

Write-Host "Certificate thumbprint: $($cert.Thumbprint)"
Write-Host "Exported PFX:          $pfxPath"

if ($SkipPackage) {
  Write-Host 'Skipping package build (-SkipPackage).'
  return
}

$env:CSC_LINK = $pfxPath
$env:CSC_KEY_PASSWORD = $Password

Write-Host 'Packaging with electron-builder (signing enabled)...'
Push-Location $repoRoot
try {
  pnpm --filter '@tinytrain/desktop' run package
} finally {
  Pop-Location
}

$exe = Join-Path $repoRoot 'artifacts\installers\win-unpacked\TinyTrain.exe'
if (Test-Path -LiteralPath $exe) {
  $sig = Get-AuthenticodeSignature -LiteralPath $exe
  Write-Host ''
  Write-Host "Signature status: $($sig.Status)"
  Write-Host "Signer:           $($sig.SignerCertificate.Subject)"
  Write-Host '(Status "UnknownError" is expected for a self-signed cert.)'
} else {
  Write-Warning "Signed executable not found at $exe"
}
