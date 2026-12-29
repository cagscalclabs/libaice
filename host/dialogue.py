"""Reviewed-form, whole utterances. Each topic has three independent word groups.
Only the on-device library holds the text. Packs never supply strings.
"""
from policy import CATALOG

NAMES = ("Core", "AIMATH", "AISCI", "AIEZ80", "AIBLUE", "AIRED")

# Features cover related terminology, including calculator-specific defensive review.
DOMAINS = (
 (
  ("math maths arithmetic numbers fractions", "What quantities are you comparing?", "How would you describe the relationship in words?", "What about the quantities is unclear?"),
  ("science lab experiment experiments", "What do you expect to observe?", "What could you measure?", "Which observation surprised you?"),
  ("study studying revision homework exam test quiz", "What part do you want to review first?", "What could you practice without notes?", "What still feels unfamiliar?"),
  ("code coding programming program computer", "What should the program do?", "How could you describe its inputs and outputs?", "Where does its behavior surprise you?"),
  ("graph graphs graphing plot chart", "What does each axis represent?", "What pattern do you notice in the graph?", "Which part of the graph needs another look?"),
  ("reading writing essay notes", "What main idea do you want to express?", "What evidence would support that idea?", "Which passage would you revisit?"),
 ),
 (
  ("geometry shapes angles triangles triangle circle circles area volume perimeter proof", "What relationships do you see in the figure?", "What information could you mark on a sketch?", "Which geometric assumption needs checking?"),
  ("functions function slope graph graphs graphing linear quadratic parabola intercept domain range", "How are the inputs and outputs related?", "What feature of the graph stands out?", "How could you check your interpretation of the graph?"),
  ("trigonometry trig sine cosine tangent radians degrees", "Which angle are you describing?", "How could a sketch clarify the angle?", "Which part of the angle description is uncertain?"),
  ("statistics probability data mean median mode distribution sampling sample chance outcomes", "What does one observation represent?", "What outcomes are possible in your model?", "What assumptions did you make about the data?"),
  ("fractions ratios proportions percents percent percentage decimals numbers arithmetic", "What represents the whole here?", "What quantities are being compared?", "How could you check the size of your estimate?"),
  ("polynomials powers exponents radicals factoring factor roots sequences logarithms logs inequalities systems", "What structure do you notice in the expression?", "What patterns do the terms have in common?", "How could you check that your rewrite preserves the meaning?"),
 ),
 (
  ("physics motion energy forces force speed velocity acceleration gravity momentum waves light electricity circuits", "Which objects belong in your system?", "What changes as time passes?", "How could you check your physical assumptions?"),
  ("chemistry chemical reaction reactions atoms molecules periodic elements bonds mass moles balancing acids bases", "Which substances are you tracking?", "What observations would indicate a change?", "What could you compare before and after the change?"),
  ("biology cell cells genetics dna inheritance organisms respiration photosynthesis anatomy", "Which structure or process are you studying?", "How does that process affect the organism?", "What evidence would support your explanation?"),
  ("ecology ecosystems environment climate weather geology earth rocks planets astronomy", "What time scale matters for this system?", "Which parts of the system interact?", "How could you test your explanation of the pattern?"),
  ("lab experiments experiment hypothesis controls control measurement units data results uncertainty", "What is your experiment designed to measure?", "Which conditions need to stay constant?", "What might account for variation in the measurements?"),
  ("science model models matter particles temperature heat pressure density gases solids liquids", "What does your model try to explain?", "What would you expect to observe?", "Where might your model stop being useful?"),
 ),
 (
  ("register registers pairs accumulator flags carry zero af hl bc de ix iy exchange ex", "Which registers need to survive this instruction?", "What do you expect the flags to show?", "How would you check the register values in a debugger?"),
  ("stack call calls return ret push pop sp abi arguments function functions routine frame", "What should the stack contain on entry?", "Which values must survive the call?", "How could you compare the stack before and after the call?"),
  ("memory addressing address pointers pointer load store ld ldir copy ram flash adl byte bytes", "What range of memory do you intend to access?", "What address width does this code assume?", "How could you verify the buffer boundaries?"),
  ("loop loops branch branches jump jr jp djnz condition counter flow", "What condition should end the loop?", "Which instruction last changed that condition?", "How could you test the boundary case?"),
  ("cycles optimize optimisation optimization speed fast multiply mlt timing performance", "Which part takes the most cycles?", "What input would give a useful timing comparison?", "How would you check that the faster version behaves the same?"),
  ("assembly asm ez80 assembler fasmg linker build debug debugger breakpoints code programming instruction instructions", "What should this routine do when it runs?", "Where could you pause execution to inspect its state?", "Which observed behavior differs from your expectation?"),
 ),
 (
  ("source provenance trusted trust download downloaded author publisher signature signatures checksum integrity file files", "Where did this calculator file come from?", "What independent evidence links it to the publisher?", "How could you verify that the copy is unchanged?"),
  ("suspect suspicious malware malicious risk safe safety virus viruses threat scan review program programs app application", "What behavior raised your concern about the program?", "What can you inspect without running it?", "What evidence would you need before trusting the program?"),
  ("appvar appvars archive storage deleted deletion modified changed ram flash memory writes permissions", "Which calculator variables changed unexpectedly?", "What records could you compare with a known good copy?", "How could you distinguish expected changes from unexpected ones?"),
  ("backup backups recovery restore restoring incident reset loss lostdata containment preserve evidence", "What information do you need to preserve first?", "Where is your last independently verified backup?", "How could you verify the recovery without risking the original?"),
  ("usb transfer transfers cable link connect connection device devices sharing serial connected", "Which devices were connected at the time?", "What transfers did you expect to see?", "How would you verify the origin of the transferred file?"),
  ("security defensive defense monitoring monitor emulator cemu logs baseline audit behavior behaviour crash crashes calculator", "What does normal behavior look like on this calculator?", "What changed between the normal and unusual sessions?", "Which observation could another reviewer reproduce?"),
 ),
 (
  ("scope authorization authorized permission permissions engagement consent owner legal ethics", "Who owns the calculator you want to test?", "What did the owner agree to let you test?", "Which actions would fall outside the agreed scope?"),
  ("recon reconnaissance surface attack attacker entry input inputs interface parser usb link", "Which inputs can an outsider control?", "Where does untrusted data first enter the program?", "Which entry point has had the least review?"),
  ("reverse reversing engineering disassembly disassemble disassembler opcode opcodes hex binary rom assembly code", "What does the disassembly suggest this routine handles?", "Which OS calls does the routine depend on?", "How could you confirm your reading of the code in a debugger?"),
  ("overflow fuzz fuzzing crash crashes corruption bounds exploit vulnerability bug bugs stack buffer", "What input triggers the unexpected behavior?", "What does the program assume about the input length?", "How could you shrink the failing input?"),
  ("lab emulator cemu sandbox environment snapshot backup restore hardware", "How will you keep the test away from anyone's real data?", "What state will you restore between tests?", "Which results need confirming on real hardware?"),
  ("report reporting disclosure disclose severity finding findings mitigation mitigate remediation patch vendor writeup", "What evidence would let someone reproduce the finding?", "Who needs to hear about this first?", "What change would remove the root cause?"),
 )
)

COMMON = {
 0: (CATALOG[0],)*3,
 1: (CATALOG[1], "Hi! What's on your mind?", "Welcome back. What shall we explore?"),
 2: (CATALOG[2], "What does the variable stand for?", "What relationship does the equation describe?"),
 3: (CATALOG[3], "What part looks familiar?", "What could you try using what you already know?"),
 4: (CATALOG[4], "Where did things stop making sense?", "What would you ask a teacher about this part?"),
 5: (CATALOG[5], "What changed when you tried that?", "How would you explain the step in your own words?"),
 12: ("You're welcome. What would you like to try next?", "Glad to help. Want to explore something else?", "What will you take away from this?"),
 13: ("I can help you think through a problem. What's the topic?", "Tell me where you're stuck and I'll ask a guiding question.", "What would you like to practice together?"),
 14: ("It's okay to feel stuck. What feels hardest right now?", "We can slow down. Which part would you like to revisit?", "Would a short break help you come back to this?"),
 15: ("What would you like me to rephrase?", "Which word or idea needs more explanation?", "How would you put the question in your own words?"),
}


def replies(domain, action):
    return COMMON[action] if action in COMMON else DOMAINS[domain][action-6][1:]
