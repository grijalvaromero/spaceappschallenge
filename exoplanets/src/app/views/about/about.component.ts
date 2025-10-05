import { Component } from '@angular/core';
import { PreloaderComponent } from '../../shared/preloader/preloader.component';
import { HeaderComponent } from '../../shared/header/header.component';

@Component({
  selector: 'app-about',
    imports: [PreloaderComponent, HeaderComponent],
  templateUrl: './about.component.html',
  styleUrl: './about.component.scss'
})
export class AboutComponent {
   loading:boolean =false
}
