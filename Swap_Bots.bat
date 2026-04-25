@echo off
powershell -NoProfile -ExecutionPolicy Bypass -Command "& {
    $ErrorActionPreference = 'Stop'
    $scriptDir = Split-Path -Parent '%~f0'

    # ── Roles available in launch_scientist.py ──────────────────────────────
    $roles = [ordered]@{
        '1' = @{ Name = 'default';    Arg = '--model';           Desc = 'Default (all phases)' }
        '2' = @{ Name = 'idea';       Arg = '--idea-model';      Desc = 'Idea generation' }
        '3' = @{ Name = 'experiment'; Arg = '--experiment-model'; Desc = 'Experiment runner' }
        '4' = @{ Name = 'fast';       Arg = '--fast-model';      Desc = 'Fast / Level-1 impl' }
        '5' = @{ Name = 'fix';        Arg = '--fix-model';       Desc = 'Fix / Level-2 linear' }
        '6' = @{ Name = 'architect';  Arg = '--architect-model'; Desc = 'Architect / Level-4' }
        '7' = @{ Name = 'writeup';    Arg = '--writeup-model';   Desc = 'Writeup' }
        '8' = @{ Name = 'review';     Arg = '--review-model';    Desc = 'Review' }
    }

    # ── Discover models ──────────────────────────────────────────────────────
    function Get-Models {
        $modelsDir = Join-Path $scriptDir 'models'
        $models = @()

        # GGUF files in models/
        if (Test-Path $modelsDir) {
            Get-ChildItem $modelsDir -Filter '*.gguf' | ForEach-Object {
                $models += @{ Label = $_.Name; Value = $_.BaseName; Source = 'gguf' }
            }
        }

        # Ollama models (if ollama is on PATH)
        if (Get-Command ollama -ErrorAction SilentlyContinue) {
            $ollamaList = ollama list 2>$null | Select-Object -Skip 1
            foreach ($line in $ollamaList) {
                $name = ($line -split '\s+')[0]
                if ($name) { $models += @{ Label = ""[ollama] $name""; Value = $name; Source = 'ollama' } }
            }
        }

        # Known API models
        $apiModels = @(
            'claude-sonnet-4-6','claude-opus-4-7','claude-haiku-4-5-20251001',
            'gpt-4o','gpt-4o-mini','gpt-4.1','gpt-4.1-mini','gpt-4.1-nano',
            'o1','o3-mini',
            'deepseek-chat','deepseek-reasoner',
            'gemini-2.0-flash','gemini-2.5-pro-preview-03-25'
        )
        foreach ($m in $apiModels) {
            $models += @{ Label = ""[api]   $m""; Value = $m; Source = 'api' }
        }

        return $models
    }

    # ── Pretty header ────────────────────────────────────────────────────────
    function Show-Header {
        Clear-Host
        Write-Host ''
        Write-Host '  ╔══════════════════════════════════════╗' -ForegroundColor Cyan
        Write-Host '  ║         AI SCIENTIST — SWAP BOTS     ║' -ForegroundColor Cyan
        Write-Host '  ╚══════════════════════════════════════╝' -ForegroundColor Cyan
        Write-Host ''
    }

    # ── Select a role ────────────────────────────────────────────────────────
    function Select-Role {
        Write-Host '  ROLES' -ForegroundColor Yellow
        foreach ($k in $roles.Keys) {
            Write-Host (""  [$k]  $($roles[$k].Desc)"")
        }
        Write-Host ''
        do {
            $choice = Read-Host '  Select role number'
        } until ($roles.ContainsKey($choice))
        return $roles[$choice]
    }

    # ── Select a model ───────────────────────────────────────────────────────
    function Select-Model {
        param($roleName)
        $models = Get-Models
        Write-Host ''
        Write-Host ""  MODELS  (for role: $roleName)"" -ForegroundColor Yellow
        for ($i = 0; $i -lt $models.Count; $i++) {
            Write-Host (""  [$($i+1)]  $($models[$i].Label)"")
        }
        Write-Host ''
        do {
            $raw = Read-Host '  Select model number'
            $idx = [int]$raw - 1
        } until ($idx -ge 0 -and $idx -lt $models.Count)
        return $models[$idx]
    }

    # ── Prompt with default ──────────────────────────────────────────────────
    function Read-WithDefault {
        param([string]$Prompt, [string]$Default)
        $raw = Read-Host ""  $Prompt [$Default]""
        if ([string]::IsNullOrWhiteSpace($raw)) { return $Default }
        return $raw.Trim()
    }

    # ── Ensure Docker network exists (idempotent) ────────────────────────────
    Show-Header
    Write-Host '  Ensuring Docker network ''aiscientist'' exists...' -ForegroundColor Cyan
    docker network create aiscientist 2>$null | Out-Null
    if ($LASTEXITCODE -eq 0) {
        Write-Host '  ✔  Network created.' -ForegroundColor Green
    } else {
        Write-Host '  ✔  Network already exists.' -ForegroundColor DarkGray
    }
    Write-Host ''

    # ── Collect run configuration ────────────────────────────────────────────
    Write-Host '  RUN CONFIGURATION' -ForegroundColor Yellow
    Write-Host '  (These become -v and -e flags on docker run)' -ForegroundColor DarkGray
    Write-Host ''

    $runDirHost = Read-WithDefault -Prompt 'Host path for run directory (bind-mounted as /runs)' -Default 'C:\runs\ai-scientist'
    $openaiBaseUrl = Read-WithDefault -Prompt 'OPENAI_BASE_URL (model endpoint seen by Aider)' -Default 'http://ollama:11434/v1'
    $openaiApiKey  = Read-WithDefault -Prompt 'OPENAI_API_KEY (use dummy for local endpoints)' -Default 'dummy'

    # Derive OLLAMA_HOST from base URL: strip trailing /v1 if present
    $ollamaHost = $openaiBaseUrl -replace '/v1/?$', ''

    Write-Host ''

    # ── Model role assignments ───────────────────────────────────────────────
    Show-Header
    Write-Host '  MODEL ASSIGNMENTS' -ForegroundColor Yellow
    Write-Host '  Assign a model to one or more roles. Skip roles to use --model default.' -ForegroundColor DarkGray
    Write-Host ''
    $assignments = [ordered]@{}

    do {
        $role  = Select-Role
        $model = Select-Model $role.Name
        $assignments[$role.Arg] = $model.Value
        Write-Host ''
        Write-Host (""  ✔  $($role.Desc)  →  $($model.Value)"") -ForegroundColor Green
        Write-Host ''
        $more = Read-Host '  Assign another role? (y/n)'
    } until ($more -notmatch '^[Yy]')

    # ── Build image ──────────────────────────────────────────────────────────
    Show-Header
    Write-Host '  Building Docker image (ai-scientist:latest)...' -ForegroundColor Cyan
    Write-Host ''
    Set-Location $scriptDir
    docker build -t ai-scientist:latest .
    if ($LASTEXITCODE -ne 0) {
        Write-Host ''
        Write-Host '  ✘  Docker build failed.' -ForegroundColor Red
        Read-Host '  Press Enter to exit'
        exit 1
    }
    Write-Host ''
    Write-Host '  ✔  Image ai-scientist:latest is ready.' -ForegroundColor Green

    # ── Assemble docker run command ──────────────────────────────────────────
    $modelArgStr = ($assignments.GetEnumerator() | ForEach-Object { ""$($_.Key) $($_.Value)"" }) -join ' '

    # Ensure host run-dir exists so the bind-mount works
    if (-not (Test-Path $runDirHost)) {
        New-Item -ItemType Directory -Path $runDirHost | Out-Null
        Write-Host ""  Created host run dir: $runDirHost"" -ForegroundColor DarkGray
    }

    $cmd = ""docker run --rm --gpus all ``"" + ""`n"" +
           ""    --network aiscientist ``"" + ""`n"" +
           ""    -v \`""$runDirHost`:/runs\`"" ``"" + ""`n"" +
           ""    -e OPENAI_BASE_URL=$openaiBaseUrl ``"" + ""`n"" +
           ""    -e OPENAI_API_KEY=$openaiApiKey ``"" + ""`n"" +
           ""    -e OLLAMA_HOST=$ollamaHost ``"" + ""`n"" +
           ""    ai-scientist:latest ``"" + ""`n"" +
           ""    --run-dir /runs ``"" + ""`n"" +
           ""    $modelArgStr""

    # ── Summary ──────────────────────────────────────────────────────────────
    Show-Header
    Write-Host '  SUMMARY' -ForegroundColor Yellow
    Write-Host ''
    Write-Host '  Network  : aiscientist' -ForegroundColor DarkGray
    Write-Host ""  Run dir  : $runDirHost  →  /runs (in container)"" -ForegroundColor DarkGray
    Write-Host ""  Base URL : $openaiBaseUrl"" -ForegroundColor DarkGray
    Write-Host ""  API key  : $openaiApiKey"" -ForegroundColor DarkGray
    Write-Host ""  Ollama   : $ollamaHost"" -ForegroundColor DarkGray
    Write-Host ''
    Write-Host '  MODEL ASSIGNMENTS' -ForegroundColor Yellow
    foreach ($a in $assignments.GetEnumerator()) {
        Write-Host (""    $($a.Key)  =  $($a.Value)"")
    }
    Write-Host ''
    Write-Host '  ─────────────────────────────────────────────────────────' -ForegroundColor DarkGray
    Write-Host '  Run command (add --phase <phase> --experiment <name>):' -ForegroundColor Yellow
    Write-Host ''
    Write-Host $cmd -ForegroundColor White
    Write-Host ''
    Write-Host '  NOTE: Your Ollama container must also be on --network aiscientist.' -ForegroundColor DarkYellow
    Write-Host '  If it is not, run:' -ForegroundColor DarkYellow
    Write-Host '    docker network connect aiscientist <ollama-container-name>' -ForegroundColor White
    Write-Host ''
    Read-Host '  Press Enter to exit'
}"
