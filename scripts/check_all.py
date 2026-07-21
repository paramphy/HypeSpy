from subprocess import run

commands = [
    ["ruff", "check", "."],
    ["black", "--check", "."],
    ["pytest", "-v"],
]

for command in commands:
    result = run(command)
    if result.returncode != 0:
        raise SystemExit(result.returncode)

print("\nAll checks passed!")
