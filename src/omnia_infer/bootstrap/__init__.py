"""The commands, and what each process is made of. It alone knows all boxes.

    container.py  Builds every part of the server and connects them.
    listener.py   Opens a second port beside the public one.
    runner.py     Starts the server: checks the folder and the port, then picks its shape.
    commands/     The `omnia-infer` commands.
    shapes/       One process, or several.
    app.py        Joins the public routes and the admin pages into one web application.
"""
