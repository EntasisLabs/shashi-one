const examples = [
  [
    "Write peaks(xs) in Python. Return a list of the indices (zero-based, ascending) of integers strictly greater than both immediate neighbors. Ignore endpoints. Return only code for one pure Python function using builtins only. No imports, I/O or input mutation.",
    "```python\ndef peaks(xs):\n    indices = []\n    for i in range(1, len(xs) - 1):\n        if xs[i] > xs[i - 1] and xs[i] > xs[i + 1]:\n            indices.append(i)\n    return indices\n```",
    "Passed the hidden tests, including the checks for input changes."
  ],
  [
    "Write exactly three lines, each with four words. The first words of the lines must be Sun, Wind, Rain in that order. Each line must end with the word home. Use only English letters and whitespace, with no word repeated except home. Ignore case. A word is any nonempty string of letters.",
    "sun warm bright home\nwind cool fresh home\nrain soft quiet home",
    "Passed the word count, line endings and uniqueness checks."
  ],
  [
    "A courier drives the same distance out and back with no stops. Outbound speed is 36 km/h and return speed is 60 km/h. What is the average speed in km/h over the entire trip? Use digits. Give only the answer.",
    "40",
    "Incorrect. The trip takes more time at the slower speed. The correct average is 45 km/h."
  ]
];
const el=id=>document.getElementById(id);
function choices(id,select){
  const buttons=Array.from(el(id).querySelectorAll("button"));
  function show(i){buttons.forEach((b,j)=>b.setAttribute("aria-pressed",String(i===j)));select(i);}
  buttons.forEach((btn,i)=>btn.addEventListener("click",()=>show(i)));
  show(0);
}
choices("tasks",i=>["prompt","reply","grade"].forEach((id,j)=>el(id).textContent=examples[i][j]));
const downloads=[
  {
    "label": "Apple Silicon",
    "hardware": "M4 · 16 GB",
    "limit": "131,072",
    "requirements": "Apple Silicon. Developer ID signed locally without a secure timestamp or Apple notarization. The download helper is a shell script.",
    "how": "Run Get-Model.command, then open Shashi One Work.app. Keep the entire folder together.",
    "url": "https://github.com/EntasisLabs/shashi-one/releases/download/v0.2.1-work-preview.2/shashi-work-macos-arm64-metal.zip",
    "size": "21.6 MB",
    "digest": "ba800eeaf1e0adf287b81c978cfd8aa9280c84965c855437afd21fe139352f7a"
  },
  {
    "label": "Linux CPU",
    "hardware": "Ryzen 5 7640HS",
    "limit": "131,072",
    "requirements": "x86-64 with Zen 4 AVX-512 BF16, VNNI, BW and DQ. Requires glibc 2.39+, GTK 3, libstdc++, libgomp and OpenSSL 3.",
    "how": "Run bash Get-Model.sh, then ./shashi in the extracted folder.",
    "url": "https://github.com/EntasisLabs/shashi-one/releases/download/v0.2.1-work-preview.2/shashi-work-linux-x64-cpu.zip",
    "size": "25.5 MB",
    "digest": "fd123f5bd6b16b17b9f7c1a8f13db79d012cde419f2b66b7f7ce372c15f0350d"
  },
  {
    "label": "Linux ROCm",
    "hardware": "Radeon 760M + Ryzen 5 7640HS",
    "limit": "131,072",
    "requirements": "Same Linux CPU and library requirements, plus Radeon gfx1103 and libamdhip64.so.7 on the loader path. The CPU verifies drafts.",
    "how": "Run bash Get-Model.sh, then ./shashi. This package selects ROCm automatically.",
    "url": "https://github.com/EntasisLabs/shashi-one/releases/download/v0.2.1-work-preview.2/shashi-work-linux-x64-rocm.zip",
    "size": "25.5 MB",
    "digest": "6975318c5fb72bbdced71b0ffe61296c67af860922ced168fe71ad4ea7c86faa"
  },
  {
    "label": "Windows CUDA",
    "hardware": "RTX 2060 · 6 GB",
    "limit": "32,768 shared¹",
    "requirements": "Unsigned. Windows 11 x64 with an NVIDIA driver and compute capability 7.5 on device zero. Close other GPU apps to free memory.",
    "how": "Extract to a new folder. Copy your V11 model beside shashi.exe, run Get-Model.cmd, then open shashi.exe.",
    "url": "https://github.com/EntasisLabs/shashi-one/releases/download/v0.2.1-work-preview.2/shashi-work-windows-x64-cuda.zip",
    "size": "23.3 MB",
    "digest": "0bc6a97e59b791c5c7a6ee663941a5765ae0f174f57b9207dd391bbcdeb7ca15"
  },
  {
    "label": "Windows Vulkan",
    "hardware": "RTX 2060 · 6 GB",
    "limit": "16,384",
    "requirements": "Unsigned. Windows 11 x64 with a Vulkan driver. BF16 cache only. Desktop startup on Intel Arc and AMD graphics remains unverified.",
    "how": "Extract to a new folder. Copy your V11 model beside shashi.exe, run Get-Model.cmd, then open shashi.exe.",
    "url": "https://github.com/EntasisLabs/shashi-one/releases/download/v0.2.1-work-preview.2/shashi-work-windows-x64-vulkan.zip",
    "size": "23.3 MB",
    "digest": "3ab0c01e837d39dba341caa3ce2fc6f015c29276ed9fa51aaacd9ff7f057e363"
  }
];
choices('platform',i=>{
 const chosen=downloads[i];
 el('requirements').textContent=chosen.requirements+' Tested on '+chosen.hardware+'.';
 el('where').textContent=chosen.how;
 el('download').href=chosen.url;
 el('download').textContent='Download '+chosen.label+' · '+chosen.size+' ↓';
 el('fingerprint').textContent=chosen.digest;
});
if(/Win/.test(navigator.platform))el('platform').children[4].click();
else if(/Linux/.test(navigator.platform)&&!/Android/.test(navigator.userAgent))el('platform').children[1].click();
const modes=[
  [13,0.92,'Direct answers were quickest. The model recalled facts well and struggled with multi-step instructions.',[10,1,2,0]],
  [21,22.14,'The model recovered 9 misses and lost one previous pass. Most gains came from following instructions.',[11,0,2,8]],
  [30,62.51,'The model recovered 18 misses and lost one previous pass. The largest gains came from following instructions and tracing code.',[11,4,6,9]]
];
const groupNames=['Knowledge','Reasoning','Code comprehension','Instruction following'];
function updateStudy(i){
  const [score,median,note,grades]=modes[i];
  el('studyScore').textContent=score;
  el('studyNote').textContent=note;
  el('studyTime').textContent='Median generation time was '+median.toFixed(2)+' seconds.';
  el('studyGroups').replaceChildren();
  grades.forEach((g,j)=>{
    const name=document.createElement('div'),result=document.createElement('b'),track=document.createElement('div'),bar=document.createElement('span');
    name.className='line';name.textContent=groupNames[j];result.textContent=g+'/12';name.append(result);
    bar.style.width=(100*g/12)+'%';track.append(bar);el('studyGroups').append(name,track);
  });
}
choices('mode',updateStudy);
el('mode').children[1].click();
