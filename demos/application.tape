Source demos/_settings.tape
Output demos/generated/application.gif
Output demos/generated/application.txt
Require pixi

Hide
Type `eval "$(pixi shell-hook --locked -s bash -e demo)"`
Enter
Sleep 2s
Type `conda() { command conda "$@" 2>&1 | sed -e "s|$(pwd -P)|<checkout>|g" -e "s|$PWD|<checkout>|g" -e "s|$HOME|~|g"; }`
Enter
Type `export PS1='$ ' && set -e -o pipefail && export APP_PREFIX="$DEMO_ROOT/application" && rm -rf "$APP_PREFIX" && clear`
Enter
Wait+Line /^\$ *$/
Show

Type "# Install the application. Its recipe brings the model and engine"
Enter
Sleep 500ms
Type@60ms `conda create -y -p "$APP_PREFIX" --override-channels -c modelconda -c conda-forge python=3.13 doc-summarizer`
Enter
Wait+Line@5m /^\$ *$/
Sleep 2s

Type "# The model, engine, and runtime came with it"
Enter
Type@60ms `conda list -p "$APP_PREFIX" '^(doc-summarizer|qwen2.5-0.5b|llamacpp-engine|llama.cpp|conda-model-core)$'`
Enter
Wait+Line /^\$ *$/
Sleep 3s

Type "# Verify the weights, then summarize synthetic text"
Enter
Type@60ms `conda run --no-capture-output -p "$APP_PREFIX" cm fetch qwen2.5-0.5b`
Enter
Wait+Line@5m /^\$ *$/
Sleep 2s
Type@60ms `conda run --no-capture-output -p "$APP_PREFIX" doc-summarizer "Conda installs applications together with their dependencies. This prototype includes a model and its inference engine in that same dependency graph."`
Enter
Wait+Line@5m /^\$ *$/
Sleep 4s
