DEXI bar counter update @VERSION@
=================================

For any drone on DEXI-OS v0.24 or later. If the drone already has it, the
installer says "Already up to date" and changes nothing. No internet is needed
on the drone.

What changes
- The bar counter no longer reads dark squares and rectangles (a screen, an
  AprilTag border, a box) as bar discs.
- A plain black disc with no bars is no longer reported as bars_0: in the AVR
  game a blank disc is not an answer, so DEXI stays silent.
- In the AVR 2026 Vision Node-RED example, the LED ring no longer turns off
  over a blank disc; it keeps the last color.
Nothing else on the drone changes. Your Node-RED flows are not touched.

Install
1. While you still have internet, download @TARBALL@ to your
   computer. The next step disconnects you from the internet.
2. Connect your computer to the drone's Wi-Fi (dexi-XXXX).
3. Open http://192.168.4.1:9999 in a browser (code-server) and sign in.
4. Drag @TARBALL@ into the file list on the left.
5. Open a terminal (menu > Terminal > New Terminal) and run:
       tar xzf @TARBALL@ && bash @DIR@/install.sh
   If your browser already unpacked the download into a folder (Safari does),
   drag the folder in instead and run only:
       bash @DIR@/install.sh
6. When it says Done, power the drone off and on.

Undo
       bash @DIR@/install.sh --rollback
   then power the drone off and on.

If it says STOPPED, nothing was changed. Send the message it printed to
DroneBlocks support.
