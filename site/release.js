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
const requirements=[
 "Apple Silicon · Tested on the 16 GB M4. The Mac build is locally signed without a secure timestamp or Apple notarization. It allows 131,072 input and 8,192 output tokens. Long prompts can take tens of minutes.",
 "Linux x86-64 · Tested on a Ryzen 5 7640HS. Requires Zen 4 with AVX-512 BF16, VNNI, BW and DQ, glibc 2.34+, libstdc++ and libgomp. Up to 4,096 input and 1,024 output tokens.",
 "Radeon 760M · Requires the Linux CPU prerequisites, gfx1103 and libamdhip64.so.7 on the dynamic loader path during installation and use. The CPU verifies drafts. Up to 4,096 input and 1,024 output tokens.",
 "Windows x64 · Unsigned executable. Tested on an RTX 2060 with 6 GB VRAM. Requires compute capability 7.5 on device zero, an NVIDIA driver and 4,100 MiB free VRAM. The prompt and response share 1,024 positions."
];
const base="https://github.com/EntasisLabs/shashi-one/releases/download/v0.1.0-preview.1";
choices("platform",i=>{
 const win=i===3;
 el('where').textContent=win?'Use Windows PowerShell. To start offline later, run & "$env:LOCALAPPDATA\\ShashiOne\\v11-preview1\\shashi.exe" serve.':'Use Terminal. To start offline later, run ~/.local/bin/shashi '+(i===2?'--backend rocm ':'')+'serve.';
 el('terminal').textContent=win?'PowerShell':'Terminal';
 el('requirements').textContent=requirements[i];
 el('commands').textContent=win?
   "& ([scriptblock]::Create((New-Object Net.WebClient).DownloadString('"+base+"/install.ps1'))) -Start":
   'curl -fsSL '+base+'/install.sh | bash -s -- --start'+(i===2?' rocm':'');
 el('inspect').href="https://github.com/EntasisLabs/shashi-one/blob/v0.1.0-preview.1/release/"+(win?'install.ps1':'install.sh');
 el('copy').textContent='Copy command';
});
if(/Win/.test(navigator.platform))el('platform').children[3].click();
else if(/Linux/.test(navigator.platform)&&!/Android/.test(navigator.userAgent))el('platform').children[1].click();
el('copy').onclick=async()=>{
 try{await navigator.clipboard.writeText(el('commands').textContent);el('copy').textContent='Copied'}
 catch{const range=document.createRange();range.selectNodeContents(el('commands'));getSelection().removeAllRanges();getSelection().addRange(range);el('copy').textContent='Selected for copying'}
};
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
