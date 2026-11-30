param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateNotNullOrEmpty()]
    [string]$SourcePath
)

$ErrorActionPreference = "Stop"
$novelExtensions = @(".txt", ".md", ".html", ".htm", ".xhtml", ".epub")

try {
    $resolvedPath = (Resolve-Path -LiteralPath $SourcePath).Path
    $source = Get-Item -LiteralPath $resolvedPath
}
catch {
    throw "Input path not found: $SourcePath"
}

$pipeline = $null
if ($source.PSIsContainer) {
    $renpyFiles = @(
        Get-ChildItem -LiteralPath $source.FullName -Recurse -File -Filter "*.rpy"
    )
    $novelFiles = @(
        Get-ChildItem -LiteralPath $source.FullName -File |
            Where-Object { $novelExtensions -contains $_.Extension.ToLowerInvariant() }
    )

    if ($renpyFiles.Count -gt 0 -and $novelFiles.Count -gt 0) {
        throw "Folder contains both .rpy and novel files. Pass a folder containing only one input type."
    }
    if ($renpyFiles.Count -gt 0) {
        $pipeline = "2"
    }
    elseif ($novelFiles.Count -gt 0) {
        $pipeline = "1"
    }
    else {
        throw "No supported files found. Pipeline 1 accepts .txt, .md, .html, .htm, .xhtml, or .epub; Pipeline 2 accepts .rpy."
    }

    $storyName = $source.Name
    $outputName = "$storyName.json"
}
else {
    $extension = $source.Extension.ToLowerInvariant()
    if ($extension -eq ".rpy") {
        $pipeline = "2"
    }
    elseif ($novelExtensions -contains $extension) {
        $pipeline = "1"
    }
    else {
        throw "Unsupported input extension '$extension'. Use .rpy, .txt, .md, .html, .htm, .xhtml, or .epub."
    }

    $storyName = $source.Directory.Name
    $outputName = "$($source.BaseName).json"
}

$pipelineFolder = if ($pipeline -eq "2") { "pipeline2_vn" } else { "pipeline1_wn" }
$outputPath = Join-Path $PSScriptRoot "data\output\$pipelineFolder\$storyName\$outputName"
$mainPath = Join-Path $PSScriptRoot "main.py"

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if ($null -eq $pythonCommand) {
        throw "Python was not found. Create the project .venv or add Python to PATH."
    }
    $python = $pythonCommand.Source
}

if ($source.PSIsContainer -and $pipeline -eq "2") {
    $sourcePrefix = $source.FullName.TrimEnd([char[]]@('\', '/')) + [System.IO.Path]::DirectorySeparatorChar
    foreach ($renpyFile in $renpyFiles) {
        $relativeSourcePath = $renpyFile.FullName.Substring($sourcePrefix.Length)
        $relativeOutputPath = [System.IO.Path]::ChangeExtension($relativeSourcePath, ".json")
        $outputPath = Join-Path $PSScriptRoot "data\output\pipeline2_vn\$storyName\$relativeOutputPath"

        Write-Host "Extracting: $relativeSourcePath"
        Write-Host "Output: $outputPath"
        & $python $mainPath --pipeline $pipeline $renpyFile.FullName -o $outputPath
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
    }
    return
}

Write-Host "Detected Pipeline $pipeline."
Write-Host "Output: $outputPath"
& $python $mainPath --pipeline $pipeline $source.FullName -o $outputPath
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
