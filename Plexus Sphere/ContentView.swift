//
//  ContentView.swift
//  Plexus Sphere
//
//  Created by Ivan Voznyi on 1/31/26.
//

import SwiftUI

struct ContentView: View {
    var linesColor: Color = .black
    var particlesColor: Color = .black
    var rotatingSpeed: CGFloat = 0.002
    var particlesSpeed: CGFloat = 0.45
    var background: Color = .white
    
    var body: some View {
        ZStack {
            Color(background).edgesIgnoringSafeArea(.all)
            PlexusView(
                linesColor: linesColor,
                particlesColor: particlesColor,
                rotatingSpeed: rotatingSpeed,
                particlesSpeed: particlesSpeed
            )
        }
    }
}

#Preview("White") {
    ContentView()
}

#Preview("Black") {
    ContentView(
        linesColor: .cyan,
        particlesColor: .cyan,
        rotatingSpeed: 0.002,
        particlesSpeed: 0.45,
        background: .black
    )
}

#Preview("Left Side") {
    ContentView()
        .scaleEffect(2.0)
        .offset(x: -250, y: 0)
}
