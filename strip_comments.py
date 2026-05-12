"""Strip comments from all .py files in code/ and save to code_clean/."""
import os, re

src = os.path.join(os.path.dirname(__file__), "code")
dst = os.path.join(os.path.dirname(__file__), "code_clean")
os.makedirs(dst, exist_ok=True)

def strip_file(content):
    lines = content.split('\n')
    result = []
    in_docstring = False
    docstring_char = None
    
    for line in lines:
        stripped = line.strip()
        
        # Handle multi-line docstrings
        if in_docstring:
            if docstring_char in stripped:
                in_docstring = False
            continue
        
        # Detect docstring start
        if stripped.startswith('"""') or stripped.startswith("'''"):
            docstring_char = stripped[:3]
            # Single-line docstring: """text"""
            if stripped.count(docstring_char) >= 2 and len(stripped) > 3:
                continue
            else:
                in_docstring = True
                continue
        
        # Skip pure comment lines (# at start after whitespace)
        if stripped.startswith('#'):
            continue
        
        # Remove inline comments (but keep # inside strings)
        # Simple approach: if line has code before #, keep the code part
        if '#' in line and not stripped.startswith('#'):
            # Check if # is inside a string
            in_str = False
            str_char = None
            cut_pos = None
            for i, ch in enumerate(line):
                if ch in ('"', "'") and not in_str:
                    in_str = True
                    str_char = ch
                elif ch == str_char and in_str:
                    in_str = False
                elif ch == '#' and not in_str:
                    cut_pos = i
                    break
            if cut_pos is not None:
                line = line[:cut_pos].rstrip()
        
        result.append(line)
    
    # Clean up excessive blank lines (max 2 consecutive)
    final = []
    blank_count = 0
    for line in result:
        if line.strip() == '':
            blank_count += 1
            if blank_count <= 2:
                final.append(line)
        else:
            blank_count = 0
            final.append(line)
    
    return '\n'.join(final)


for fname in sorted(os.listdir(src)):
    if not fname.endswith('.py'):
        continue
    
    with open(os.path.join(src, fname), 'r', encoding='utf-8') as f:
        content = f.read()
    
    cleaned = strip_file(content)
    
    with open(os.path.join(dst, fname), 'w', encoding='utf-8') as f:
        f.write(cleaned)
    
    orig = len([l for l in content.split('\n') if l.strip()])
    clean = len([l for l in cleaned.split('\n') if l.strip()])
    print(f"  {fname}: {orig} -> {clean} lines")

print(f"\nDone! Saved to: {dst}")
