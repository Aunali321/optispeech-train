import os
import subprocess
import sys

# --- Configuration ---
OPTISPEECH_REPO = "https://github.com/thewh1teagle/optispeech"
OPTISPEECH_BRANCH = "he-v1"
OPTISPEECH_DIR = "optispeech"

SYSTEM_DEPS = ["cmake", "nvtop", "htop", "p7zip-full", "aria2", "clang-18"]
PYTHON_DEPS = ["ospeech", "piper_phonemize", "datasets", "torch", "torchaudio==2.3.1", "pandas", "soundfile"]

# --- Helper Functions ---

def run_command(command, cwd=None, check=True, shell=False):
    """Runs a command in a subprocess and streams its output."""
    if shell:
        command = " ".join(command)
    print(f"Executing: {command}")
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        cwd=cwd,
        bufsize=1,
        universal_newlines=True,
        shell=shell
    )
    for line in process.stdout:
        print(line, end="")
    process.wait()
    if check and process.returncode != 0:
        print(f"Error: Command '{command}' failed with exit code {process.returncode}")
        sys.exit(process.returncode)

def install_system_deps():
    """Installs system dependencies using apt-get."""
    print("--- Installing System Dependencies ---")
    print("This step requires sudo privileges to install packages.")
    print("You may be prompted for your password.")

    run_command(["sudo", "apt-get", "update"])

    # Install llvm script
    run_command(["wget", "-O", "-", "https://apt.llvm.org/llvm.sh", "|", "sudo", "bash"], shell=True)

    apt_command = ["sudo", "apt-get", "install", "-y"] + SYSTEM_DEPS
    run_command(apt_command)

    # Create symlinks for clang
    print("--- Creating symlinks for clang ---")
    run_command(["sudo", "ln", "-s", "/usr/bin/clang-18", "/usr/bin/clang"], check=False)
    run_command(["sudo", "ln", "-s", "/usr/bin/clang++-18", "/usr/bin/clang++"], check=False)


def setup_optispeech():
    """Clones and sets up the optispeech repository."""
    if os.path.isdir(OPTISPEECH_DIR):
        print(f"--- {OPTISPEECH_DIR} directory already exists. Skipping clone. ---")
    else:
        print(f"--- Cloning {OPTISPEECH_DIR} repository ---")
        run_command(["git", "clone", OPTISPEECH_REPO, "-b", OPTISPEECH_BRANCH])

    # Change into optispeech directory for subsequent commands
    os.chdir(OPTISPEECH_DIR)
    print(f"--- Changed directory to {os.getcwd()} ---")

    # Install uv
    print("--- Installing uv ---")
    run_command(["curl", "-LsSf", "https://astral.sh/uv/install.sh", "|", "sh"], shell=True)

    # Create virtual environment
    print("--- Creating virtual environment with uv ---")
    run_command(["/root/.cargo/bin/uv", "venv"])

    # Install dependencies
    print("--- Installing Python dependencies with uv ---")
    uv_pip_install = ["/root/.cargo/bin/uv", "pip", "install", "-e", "."] + PYTHON_DEPS
    run_command(uv_pip_install)


def main():
    """Main function to run the setup process."""
    print("--- Starting Environment Setup ---")

    install_system_deps()
    setup_optispeech()

    print("--- Environment Setup Complete! ---")
    print(f"Please run scripts from within the '{OPTISPEECH_DIR}' directory.")

if __name__ == "__main__":
    main()
