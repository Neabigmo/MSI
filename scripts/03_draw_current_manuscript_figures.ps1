param(
    [Parameter(Mandatory = $true)]
    [string]$ProcessedData,
    [string]$NatureSkills = ""
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$output = Join-Path $repoRoot "figures/generated/current_manuscript"
$results = Join-Path $repoRoot "results/manuscript_current"

Push-Location $repoRoot
try {
    python src/draw_figure_1a.py --data $ProcessedData --results $results --output $output
    if ($LASTEXITCODE -ne 0) { throw "Figure 1A drawing failed with exit code $LASTEXITCODE" }

    $figureSourceData = Join-Path $output "figure_1a_source_data"
    $argsMain = @(
        "src/draw_main_figures.py",
        "--data", $results,
        "--figure-source-data", $figureSourceData,
        "--output", $output
    )
    if ($NatureSkills) {
        $argsMain += @("--nature-skills", $NatureSkills)
    }
    python @argsMain
    if ($LASTEXITCODE -ne 0) { throw "Main and supplementary figure drawing failed with exit code $LASTEXITCODE" }
}
finally {
    Pop-Location
}
