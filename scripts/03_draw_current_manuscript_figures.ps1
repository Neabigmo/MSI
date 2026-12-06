param(
    [string]$NatureSkills = ""
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$output = Join-Path $repoRoot "figures/generated/current_manuscript"
$results = Join-Path $repoRoot "results/manuscript_current"
$html = Join-Path $output "figure_1a.html"

Push-Location $repoRoot
try {
    python src/draw_figure_1a.py --html $html --output-dir $output
    if ($LASTEXITCODE -ne 0) { throw "Figure 1A rendering failed with exit code $LASTEXITCODE" }

    $argsMain = @(
        "src/draw_main_figures.py",
        "--data", $results,
        "--figure-source-data", (Join-Path $output "figure_1a_source_data"),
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
