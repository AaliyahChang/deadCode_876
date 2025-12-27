import pandas as pd
import time
from together import Together
import os
from pathlib import Path
import subprocess
from datetime import datetime, timedelta

client = Together(api_key=os.getenv("TOGETHER_API_KEY"))

REPOS = {
    'numpy': 'numpy/numpy',
    'transformers': 'transformers/transformers', 
    'requests': 'requests/requests',
    'django': 'django/django',
    'flask': 'flask/flask'
}

def mine_deletions(repo_path, project_name, years=5):
    since_date = (datetime.now() - timedelta(days=years*365)).strftime('%Y-%m-%d')
    
    os.chdir(repo_path)
    
    cmd = f'git log --since="{since_date}" --diff-filter=D --pretty=format:"%H|%s" --name-only -- "*.py"'
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    
    deletions = []
    lines = result.stdout.split('\n')
    
    commit_hash, message = None, None
    for line in lines:
        if '|' in line:
            commit_hash, message = line.split('|', 1)
        elif line.endswith('.py') and commit_hash:
            diff_cmd = f'git show {commit_hash} -- {line}'
            diff = subprocess.run(diff_cmd, shell=True, capture_output=True, text=True)
            
            for diff_line in diff.stdout.split('\n'):
                if diff_line.startswith('-def ') and not diff_line.startswith('---'):
                    func_name = diff_line[5:].split('(')[0].strip()
                    deletions.append({
                        'project': project_name,
                        'commit': commit_hash,
                        'message': message,
                        'file_path': line,
                        'function_name': func_name
                    })
    
    return deletions

def check_llama(commit_msg, file_path, func_name):
    # double check after i manually reviewed everything
    
    prompt = f"""Function '{func_name}' was deleted from {file_path}.
Commit: {commit_msg}

Was this dead code? Why was it removed?

Format:
DEAD: yes/no
REASON: brief explanation
CONFIDENCE: low/medium/high"""

    try:
        resp = client.chat.completions.create(
            model="meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=150,
            temperature=0.1
        )
        return resp.choices[0].message.content
    except Exception as e:
        return None

def parse_llama_output(text):
    if not text:
        return {}
    
    data = {}
    for line in text.split('\n'):
        if 'DEAD:' in line.upper():
            data['is_dead'] = 'yes' in line.lower()
        elif 'REASON:' in line.upper():
            data['reason'] = line.split(':', 1)[1].strip()
        elif 'CONFIDENCE:' in line.upper():
            data['confidence'] = line.split(':')[1].strip().lower().split()[0]
    
    return data


print("Mining repositories for function deletions...\n")

all_deletions = []
base_path = Path('.')

for repo_name, repo_url in REPOS.items():
    repo_path = base_path / repo_name
    if not repo_path.exists():
        print(f"Cloning {repo_name}...")
        subprocess.run(f'git clone https://github.com/{repo_url}.git', shell=True, cwd=base_path)
    
    print(f"Analyzing {repo_name}...")
    deletions = mine_deletions(repo_path, repo_name)
    all_deletions.extend(deletions)
    print(f"  Found {len(deletions)} deletions")

df = pd.DataFrame(all_deletions)
df.to_csv('all_deletions.csv', index=False)
print(f"\nTotal deletions found: {len(df)}")

# now manually review eveything in all_deletions.csv
print("\n--- MANUAL VERIFICATION PHASE ---")
print("Review the deletions in all_deletions.csv")
print("Add columns: manual_is_dead, manual_reason")
input("Press Enter when manual verification is complete...")

df = pd.read_csv('all_deletions.csv')

if 'manual_is_dead' not in df.columns:
    print("Manual verification columns not found. Exiting.")
    exit(1)

# use llama to valdiate what i already classified
print("\nRunning Llama validation on manually reviewed samples...")

df['llama_agrees'] = None
df['llama_confidence'] = None
df['llama_note'] = None

manually_reviewed = df[df['manual_is_dead'].notna()]
print(f"Validating {len(manually_reviewed)} manually reviewed entries")

for idx, row in manually_reviewed.iterrows():
    if idx % 20 == 0:
        print(f"Progress: {idx}/{len(manually_reviewed)}")
    
    llama_resp = check_llama(row['message'], row['file_path'], row['function_name'])
    parsed = parse_llama_output(llama_resp)
    
    if parsed:
        df.at[idx, 'llama_agrees'] = parsed.get('is_dead') == row['manual_is_dead']
        df.at[idx, 'llama_confidence'] = parsed.get('confidence')
        df.at[idx, 'llama_note'] = parsed.get('reason')
    
    time.sleep(0.2)

df.to_csv('deletions_validated.csv', index=False)

# quick summary
print("\n--- RESULTS ---")
manually_dead = manually_reviewed['manual_is_dead'].sum()
print(f"Manually classified as dead: {manually_dead}/{len(manually_reviewed)}")

agreement = df['llama_agrees'].sum()
total_compared = df['llama_agrees'].notna().sum()
if total_compared > 0:
    print(f"Llama agreement rate: {agreement}/{total_compared} ({100*agreement/total_compared:.1f}%)")

print("\nBreakdown by project:")
for proj in df['project'].unique():
    proj_df = df[df['project'] == proj]
    dead = proj_df[proj_df['manual_is_dead'] == True]
    print(f"  {proj}: {len(dead)}/{len(proj_df)} dead")

print(f"\nFinal data saved to: deletions_validated.csv")
