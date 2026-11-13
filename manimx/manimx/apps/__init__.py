"""The applications: manimx's parts put together (ADR-0003, layer 8).

An application holds no machinery of its own. Each module here names a
Service (what the application does behind the port) and puts it
together with the parts it needs: a source of animation, a driver, the
port with a picture adapter, a host and its views.

======================  =====================================================
``presentation.py``     a deck presented live: audience and presenter views
``player.py``           the interactive video: a recorded talk, played and
                        tried out while paused
``dopesheet.py``        hand-set keys of one scene, edited live; a scene
                        document's nodes too
``playerfile.py``       a recorded talk as a file that plays without Python
                        (``manimx publish``), with views/browser.html
``playground.py``       scenes written in the browser, run in Pyodide
``editor/``             the project editor (``manimx ui``): the timeline,
                        clips, audio, scripts, settings, rendering and the
                        OTIO session; its preview through the port
                        (``EditorService``), its edits as HTTP requests
======================  =====================================================
"""
