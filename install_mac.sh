#!/bin/bash
# Installs "MRT3 Client.app" in ~/Applications. No admin rights needed.
#   curl -fsSL http://SERVER:8765/install_mac.sh | bash -s SERVER        (SERVER or SERVER:PORT)
set -euo pipefail

# Closes a copy that is already running; otherwise opening the new one would only bring back the old page.
close_running() {
    local url pid i
    url=$(cat "$HOME/.mrt3_client.url" 2>/dev/null) || return 0
    [[ $url =~ ^http://127\.0\.0\.1:([0-9]+)/$ ]] || return 0
    [ "$(curl -fs -m 2 "${url}ping" || true)" = mrt3-client ] || return 0
    pid=$(lsof -nP -t -iTCP:"${BASH_REMATCH[1]}" -sTCP:LISTEN || true); [ -n "$pid" ] || return 0
    echo "Closing the copy that is running..."; kill $pid || true
    for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do curl -fs -m 1 "${url}ping" >/dev/null || break; sleep .3; done
    sleep 4                                                  # the app itself notices and quits
}

main() {
    local server=${1:-} app="$HOME/Applications/MRT3 Client.app" uv="" tmp res plist
    [[ $server =~ ^[A-Za-z0-9._-]+(:[0-9]+)?$ ]] || { echo "Give the server's address: ... | bash -s SERVER" >&2; exit 1; }
    [ "$(uname)" = Darwin ] || { echo "This installer is for macOS." >&2; exit 1; }
    [[ $server == *:* ]] || server=$server:8765
    export PATH="$PATH:$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin"
    uv=$(command -v uv) || { echo "This needs uv, which runs Python programs. Install it, then run this again:
    curl -LsSf https://astral.sh/uv/install.sh | sh      (or: brew install uv)" >&2; exit 1; }

    tmp=$(mktemp -d); trap "rm -rf '$tmp'" EXIT
    curl -fsS "http://$server/mrt3_client.py" -o "$tmp/mrt3_client.py"
    echo "Fetching Python, numpy and sounddevice if they are not here yet..."
    "$uv" run --quiet --script "$tmp/mrt3_client.py" --help >/dev/null </dev/null

    # osacompile makes a small native app. A bare shell script as the main program can trigger a Rosetta
    # prompt and miss out on the microphone prompt. The app stays open while the client runs, so macOS
    # ties the microphone permission to it, and opening it again brings the page back.
    cat >"$tmp/app.applescript" <<'APPLESCRIPT'
property clientPid : ""
on startClient()
    return do shell script quoted form of (POSIX path of (path to me) & "Contents/Resources/launch.sh") & " >/dev/null 2>&1 & echo $!"
end startClient
on run
    set clientPid to startClient()
end run
on reopen
    startClient()
end reopen
on idle
    try
        do shell script "/bin/kill -0 " & clientPid
    on error
        quit
    end try
    return 2
end idle
on quit
    try
        do shell script "/bin/kill " & clientPid
    end try
    continue quit
end quit
APPLESCRIPT
    osacompile -s -o "$tmp/MRT3 Client.app" "$tmp/app.applescript"
    res="$tmp/MRT3 Client.app/Contents/Resources"; plist="$tmp/MRT3 Client.app/Contents/Info.plist"
    cp "$tmp/mrt3_client.py" "$res/"
    { echo '#!/bin/bash'; printf 'UV=%q SERVER=%q\n' "$uv" "$server"; cat <<'LAUNCH'
# Apps opened from Finder get a bare PATH, hence the full path to uv.
PATH="$PATH:$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$HOME/.cargo/bin"
mkdir -p "$HOME/Library/Logs"; exec >>"$HOME/Library/Logs/MRT3 Client.log" 2>&1
[ -x "$UV" ] || UV=$(command -v uv) || {
    osascript -e 'display alert "MRT3 Client needs uv" message "Install it from docs.astral.sh/uv, then open MRT3 Client again."'; exit 1; }
cd "$(dirname "$0")" || exit 1
off=--offline; "$UV" run --offline --script mrt3_client.py --help >/dev/null 2>&1 || off=   # works without internet once installed
# The installer's address is used on the first run after installing; from then on the page's own setting counts.
[ "$HOME/.mrt3_client.json" -nt mrt3_client.py ] && exec "$UV" run $off --script mrt3_client.py
exec "$UV" run $off --script mrt3_client.py --server "$SERVER"
LAUNCH
    } >"$res/launch.sh"; chmod +x "$res/launch.sh"
    chmod -f a-w "$res/Scripts/main.scpt" || true            # or the applet saves its state there and breaks its signature
    set_key() { plutil -replace "$1" "$2" "$3" "$plist"; }
    set_key CFBundleIdentifier -string local.mrt3.client
    set_key CFBundleName -string "MRT3 Client"
    set_key NSMicrophoneUsageDescription -string "MRT3 Client sends the input you choose to your server, which plays along with it."
    set_key NSLocalNetworkUsageDescription -string "MRT3 Client exchanges audio with your server on this network."
    codesign --force --sign - "$tmp/MRT3 Client.app"        # the edits above undid osacompile's signature

    close_running
    mkdir -p "$HOME/Applications"; rm -rf "$app"; mv "$tmp/MRT3 Client.app" "$app"
    echo "Installed: $app"
    open "$app" && echo "Opening it now. Allow the microphone and local network if macOS asks."
}

main "$@"
