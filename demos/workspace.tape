Source demos/_settings.tape
Output demos/generated/workspace.gif
Output demos/generated/workspace.txt
Require pixi

Hide
Type `eval "$(pixi shell-hook --locked -s bash -e demo)"`
Enter
Sleep 2s
Type `conda() { command conda "$@" 2>&1 | sed -e "s|$(pwd -P)|<checkout>|g" -e "s|$PWD|<checkout>|g" -e "s|$HOME|~|g"; }`
Enter
Type `export PS1='$ ' && set -e -o pipefail && cd "$DEMO_ROOT/workspace" && clear`
Enter
Wait+Line /^\$ *$/
Show

Type "# Declare an application environment and its tasks"
Enter
Sleep 500ms
Type@60ms "cat examples/workspace/conda.toml"
Enter
Wait+Line /^\$ *$/
Sleep 4s
Type@60ms `conda task --file "$PWD/examples/workspace/conda.toml" list`
Enter
Wait+Line /^\$ *$/
Sleep 2s

Type "# Fetch through the shared plugin-free runtime"
Enter
Type@60ms `conda task --file "$PWD/examples/workspace/conda.toml" run -e runtime fetch`
Enter
Wait+Line@5m /^\$ *$/
Sleep 2s
Type "# Run the declared application task"
Enter
Type@60ms `conda task --file "$PWD/examples/workspace/conda.toml" run -e runtime summarize`
Enter
Wait+Line@5m /^\$ *$/
Sleep 4s

Type "# Reinstall exact package artifacts from the local lock"
Enter
Type@60ms `conda workspace --file "$PWD/examples/workspace/conda.toml" install -e runtime --locked -y`
Enter
Wait+Line@5m /^\$ *$/
Sleep 3s
