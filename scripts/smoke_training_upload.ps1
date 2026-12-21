param(
    [string]$BaseUrl = "http://127.0.0.1:8000",
    [string]$CsvPath = "",
    [string]$ExpectedModelPrefix = "mlflow:weather_aus_rain_classifier@champion"
)

$ErrorActionPreference = "Stop"

# 1. Create a tiny synthetic CSV if none was supplied
$tempCsvCreated = $false
if ([string]::IsNullOrWhiteSpace($CsvPath)) {
    $CsvPath = Join-Path $env:TEMP "smoke_weather_upload.csv"
    @"
Location,MinTemp,MaxTemp,Rainfall,RainToday,RainTomorrow,Humidity3pm,Pressure9am
Sydney,14.5,21.8,0.0,No,No,55,1018
Melbourne,10.2,15.4,4.2,Yes,Yes,84,1009
"@ | Set-Content -Path $CsvPath -Encoding UTF8
    $tempCsvCreated = $true
}

try {
    if (-not (Test-Path $CsvPath)) {
        throw "CSV file not found: $CsvPath"
    }

    # 2. Capture baseline /predict/ source before upload training
    $beforePredict = Invoke-RestMethod -Method Post `
        -Uri "$BaseUrl/predict/" `
        -ContentType "application/json" `
        -Body '{"records":{"location":"Sydney","mintemp":15.0,"maxtemp":22.0,"raintoday":"No"},"return_probabilities":true}'

    Write-Host "BEFORE /training/upload -> source=$($beforePredict.active_model_source) prob=$($beforePredict.probabilities[0])" -ForegroundColor Yellow

    # 3. Upload CSV to POST /training/upload (multipart/form-data)
    $curlExe = Get-Command curl.exe -ErrorAction SilentlyContinue
    if ($curlExe) {
        $rawUpload = & curl.exe -sS -X POST "$BaseUrl/training/upload" -F "file=@$CsvPath;type=text/csv"
        $uploadRes = $rawUpload | ConvertFrom-Json
        if ($uploadRes.PSObject.Properties["detail"]) {
            throw "/training/upload error: $($uploadRes.detail)"
        }
    } else {
        Add-Type -AssemblyName System.Net.Http
        $client = New-Object System.Net.Http.HttpClient
        $content = New-Object System.Net.Http.MultipartFormDataContent
        $bytes = [System.IO.File]::ReadAllBytes($CsvPath)
        $byteContent = New-Object System.Net.Http.ByteArrayContent(,$bytes)
        $byteContent.Headers.ContentType = [System.Net.Http.Headers.MediaTypeHeaderValue]::Parse("text/csv")
        $content.Add($byteContent, "file", [System.IO.Path]::GetFileName($CsvPath))
        $response = $client.PostAsync("$BaseUrl/training/upload", $content).Result
        $response.EnsureSuccessStatusCode()
        $uploadRes = $response.Content.ReadAsStringAsync().Result | ConvertFrom-Json
    }

    if (-not $uploadRes.mlflow) {
        throw "Expected 'mlflow' promotion metadata in /training/upload response."
    }
    if (-not $uploadRes.active_model_source) {
        throw "Expected 'active_model_source' in /training/upload response."
    }
    if (-not $uploadRes.active_model_source.StartsWith($ExpectedModelPrefix)) {
        throw "Unexpected active_model_source '$($uploadRes.active_model_source)' (expected prefix '$ExpectedModelPrefix')."
    }

    Write-Host "UPLOAD OK -> version=$($uploadRes.mlflow.version) promoted=$($uploadRes.mlflow.promoted) metric=$($uploadRes.mlflow.candidate_metric) source=$($uploadRes.active_model_source)" -ForegroundColor Green

    # 4. Verify subsequent /predict/ uses the reloaded champion source
    $afterPredict = Invoke-RestMethod -Method Post `
        -Uri "$BaseUrl/predict/" `
        -ContentType "application/json" `
        -Body '{"records":{"location":"Sydney","mintemp":15.0,"maxtemp":22.0,"raintoday":"No"},"return_probabilities":true}'

    if ($afterPredict.active_model_source -ne $uploadRes.active_model_source) {
        throw "Predict source mismatch after upload: got '$($afterPredict.active_model_source)', expected '$($uploadRes.active_model_source)'."
    }

    Write-Host "AFTER /training/upload -> source=$($afterPredict.active_model_source) prob=$($afterPredict.probabilities[0])" -ForegroundColor Green
}
finally {
    if ($tempCsvCreated -and (Test-Path $CsvPath)) {
        Remove-Item $CsvPath -Force -ErrorAction SilentlyContinue
    }
}