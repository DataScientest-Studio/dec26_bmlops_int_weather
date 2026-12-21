param(
    [string]$BaseUrl = "http://127.0.0.1:8000",
    [string]$ExpectedModelSource = "mlflow:weather_aus_rain_classifier@champion"
)

$ErrorActionPreference = "Stop"

function Invoke-PredictSmokeCase {
    param(
        [string]$Name,
        [hashtable]$Payload,
        [int]$ExpectedCount,
        [bool]$ExpectProbabilities
    )

    $jsonBody = $Payload | ConvertTo-Json -Depth 6
    $res = Invoke-RestMethod -Method Post `
        -Uri "$BaseUrl/predict/" `
        -ContentType "application/json" `
        -Body $jsonBody

    if ($res.count -ne $ExpectedCount) {
        throw "[$Name] count mismatch: expected $ExpectedCount, got $($res.count)"
    }
    if ($res.predictions.Count -ne $ExpectedCount) {
        throw "[$Name] predictions length mismatch: expected $($res.predictions.Count)"
    }
    if ($ExpectedModelSource -and -not [string]::IsNullOrEmpty($res.active_model_source)) {
        if (-not $res.active_model_source.StartsWith($ExpectedModelSource)) {
            Write-Warning "[$Name] active_model_source is '$($res.active_model_source)' (expected prefix '$ExpectedModelSource')"
        }
    }

    $hasProbs = ($null -ne $res.PSObject.Properties["probabilities"]) -and ($null -ne $res.probabilities)
    if ($ExpectProbabilities -and -not $hasProbs) {
        throw "[$Name] expected probabilities in response, but they were missing/null"
    }
    if ($hasProbs -and $res.probabilities.Count -ne $ExpectedCount) {
        throw "[$Name] probabilities length mismatch: expected $($res.probabilities.Count)"
    }

    Write-Host "PASS [$Name] -> source=$($res.active_model_source) count=$($res.count) preds=$($res.predictions -join ',') probs=$($res.probabilities -join ',')" -ForegroundColor Green
}

# 1. Single-row baseline (lowercase keys, probabilities=true)
Invoke-PredictSmokeCase `
    -Name "single-row-lowercase" `
    -ExpectedCount 1 `
    -ExpectProbabilities $true `
    -Payload @{
        records              = @{
            location  = "Sydney"
            mintemp   = 15.0
            maxtemp   = 22.0
            raintoday = "No"
        }
        return_probabilities = $true
    }

# 2. Multi-row batch (mixed rain/dry signals + varying locations)
Invoke-PredictSmokeCase `
    -Name "batch-3-rows" `
    -ExpectedCount 3 `
    -ExpectProbabilities $true `
    -Payload @{
        records              = @(
            @{ location = "Sydney";    mintemp = 15.0; maxtemp = 22.0; raintoday = "No" }
            @{ location = "Melbourne"; mintemp = 9.5;  maxtemp = 14.0; raintoday = "Yes"; humidity3pm = 88 }
            @{ location = "Perth";     mintemp = 21.0; maxtemp = 35.0; raintoday = "No";  humidity3pm = 22 }
        )
        return_probabilities = $true
    }

# 3. Missing optional/categorical features (tests fill_value=0 & numeric casting)
Invoke-PredictSmokeCase `
    -Name "missing-features-sparse" `
    -ExpectedCount 2 `
    -ExpectProbabilities $true `
    -Payload @{
        records              = @(
            @{ mintemp = 12.0; maxtemp = 18.0 }
            @{ raintoday = "Yes" }
        )
        return_probabilities = $true
    }

# 4. Explicit probabilities=false check
Invoke-PredictSmokeCase `
    -Name "batch-no-probabilities" `
    -ExpectedCount 2 `
    -ExpectProbabilities $false `
    -Payload @{
        records              = @(
            @{ location = "Brisbane"; mintemp = 18.0; maxtemp = 27.0; raintoday = "No" }
            @{ location = "Hobart";   mintemp = 7.0;  maxtemp = 13.0; raintoday = "Yes" }
        )
        return_probabilities = $false
    }

Write-Host "`nAll /predict/ smoke tests passed." -ForegroundColor Cyan